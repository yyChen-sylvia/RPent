# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stage-specific RoboRubric progress monitor for ``rldx_skill`` / ``rldx_arm`` calls.

v2.1 Real-World Deployable Design (zero simulator rollback, fixed ``RLDX_MAX_CHUNKS=40``):
  1. Sticky Macro English Rubric + optional 1-Demo anchor (``dynamic`` mode):
     - ``stage_goal`` and ``stage_rubric`` are OPTIONAL on ``rldx_skill``/``rldx_arm``.
     - Reuses active rubric within the same stage (zero per-step rewrite overhead),
       enforces ASCII English, and initializes from the task's 1-Demo macro rubric
       when an anchor JSONL file is provided.
  2. Compact Deduped Sliding Window + Truth-Grounded Calibration:
     - Shows ``active_rubric`` once at top level; history stores compact single-line traces.
     - Cross-checks high visual scores (``E >= 0.80`` or ``pred == K``) against unmet
       ``task_progress`` predicates to suppress visual over-optimism.
  3. Unilateral Execution Anomaly Interrupt (real-world physical safety brake):
     - NEVER stops early on high progress (avoids premature micro-state truncation).
     - Stops mid-call at ``c=28`` ONLY on severe regression (``prev_max_E - cur_E >= 0.30``)
       or unexpected grasp drop with low visual progress (``cur_E < 0.45``) and no
       ``task_progress`` gain.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Sequence
from urllib.request import ProxyHandler, build_opener

import numpy as np
from pydantic import Field

from robots.robocasa.roborubric_client import (
    CASE_ID_ENV,
    CUSTOM_INSTRUCTIONS,
    DEFAULT_TIMEOUT_S,
    ROBOREWARD_DEFAULT_CRITERIA,
    ROBOREWARD_DEFAULT_INSTRUCTIONS,
    _encode_rgb_png,
    load_rubric_entry,
    query_roborubric_score,
)
from rpent.tools import Tool, ToolResult
from rpent.tools.base import tool

STAGE_RUBRIC_MODE_ENV = "RPENT_STAGE_RUBRIC_MODE"
STAGE_RUBRIC_ENDPOINT_ENV = "RPENT_STAGE_RUBRIC_ENDPOINT"
STAGE_RUBRIC_TIMEOUT_ENV = "RPENT_STAGE_RUBRIC_TIMEOUT_S"
STAGE_RUBRIC_CHECKPOINTS_ENV = "RPENT_STAGE_RUBRIC_CHECKPOINTS"
STAGE_RUBRIC_WINDOW_SIZE_ENV = "RPENT_STAGE_RUBRIC_WINDOW_SIZE"
STAGE_RUBRIC_FRAME_LAYOUT_ENV = "RPENT_STAGE_RUBRIC_FRAME_LAYOUT"
STAGE_RUBRIC_ANCHOR_FILE_ENV = "RPENT_STAGE_RUBRIC_ANCHOR_FILE"
STAGE_RUBRIC_ANOMALY_STOP_ENV = "RPENT_STAGE_RUBRIC_ANOMALY_STOP"
STAGE_RUBRIC_COMPACT_ENV = "RPENT_STAGE_RUBRIC_COMPACT"

DEFAULT_STAGE_CHECKPOINTS = (15, 28)
DEFAULT_WINDOW_SIZE = 4
DEFAULT_STAGE_FRAME_LAYOUT = "7plus1"

_LEADING_NUM_RE = re.compile(r"^\s*(?:L(?:evel)?\s*)?\d+\s*[:\-.)]\s*", re.IGNORECASE)


def parse_checkpoints(raw: str | None) -> tuple[int, ...]:
    if raw is None or not raw.strip():
        return DEFAULT_STAGE_CHECKPOINTS
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        val = int(s)
        if val >= 1 and val not in out:
            out.append(val)
    return tuple(sorted(out)) if out else DEFAULT_STAGE_CHECKPOINTS


def _is_english_ascii(text: str) -> bool:
    if not text:
        return False
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    # Allow minor punctuation (e.g. smart quotes/arrows), reject CJK / non-English rubrics.
    return (non_ascii / max(1, len(text))) < 0.05


def normalize_stage_rubric(
    options: Sequence[str] | None, *, require_english: bool = False
) -> list[str]:
    """Clean planner-authored ordered stage rubric options into 2..8 crisp descriptions."""
    if not options:
        return []
    cleaned: list[str] = []
    for item in options:
        if not isinstance(item, str):
            continue
        text = " ".join(item.strip().split())
        if not text:
            continue
        stripped = _LEADING_NUM_RE.sub("", text).strip()
        cand = stripped or text
        if require_english and not _is_english_ascii(cand):
            return []
        cleaned.append(cand)
    if len(cleaned) < 2:
        return []
    return cleaned[:8]


def build_stage_question(
    *,
    mode: str,
    task_language: str,
    stage_goal: str | None,
    stage_rubric: Sequence[str] | None,
    anchor_levels: Sequence[str] | None = None,
    require_english: bool = False,
) -> tuple[str, str, dict[str, Any], list[str]]:
    """Return ``(rubric_source, effective_goal, question_spec, display_levels)``."""
    if mode == "dynamic":
        levels = normalize_stage_rubric(stage_rubric, require_english=require_english)
        if len(levels) >= 2:
            criteria = {
                str(i + 1): f"{i + 1} - {desc}" for i, desc in enumerate(levels)
            }
            q_spec = {
                "type": "score",
                "instructions": CUSTOM_INSTRUCTIONS,
                "criteria": criteria,
            }
            raw_goal = " ".join((stage_goal or "").strip().split())
            if require_english and raw_goal and not _is_english_ascii(raw_goal):
                raw_goal = ""
            goal = raw_goal or task_language
            display = [f"L{i + 1}: {desc}" for i, desc in enumerate(levels)]
            return "astra_dynamic", goal, q_spec, display
        if anchor_levels and len(anchor_levels) >= 2:
            criteria = {
                str(i + 1): f"{i + 1} - {desc}" for i, desc in enumerate(anchor_levels)
            }
            q_spec = {
                "type": "score",
                "instructions": CUSTOM_INSTRUCTIONS,
                "criteria": criteria,
            }
            display = [f"L{i + 1}: {desc}" for i, desc in enumerate(anchor_levels)]
            return "demo1_anchor", task_language, q_spec, display
        source = "fallback_rgen"
    else:
        source = "rgen"

    q_spec = {
        "type": "score",
        "instructions": ROBOREWARD_DEFAULT_INSTRUCTIONS,
        "criteria": dict(ROBOREWARD_DEFAULT_CRITERIA),
    }
    display = [ROBOREWARD_DEFAULT_CRITERIA[str(i)] for i in range(1, 6)]
    return source, task_language, q_spec, display


def load_anchor_levels(
    anchor_file: Path | None,
    *,
    case_id: str | None = None,
    task_language: str | None = None,
) -> list[str]:
    """Load ordered macro descriptions from a 1-demo rubric JSONL file."""
    if anchor_file is None or not anchor_file.is_file():
        return []
    try:
        entry = load_rubric_entry(
            anchor_file, case_id=case_id, task_language=task_language
        )
        levels = entry.get("levels") or []
        ordered = sorted(levels, key=lambda x: int(x.get("level", 0)))
        out = [
            " ".join(str(x.get("description", "")).strip().split())
            for x in ordered
            if str(x.get("description", "")).strip()
        ]
        return out if len(out) >= 2 else []
    except Exception:
        return []


def _tp_true_count(tp: dict[str, Any] | None) -> int:
    if not isinstance(tp, dict):
        return 0
    return sum(
        1
        for k, v in tp.items()
        if isinstance(v, bool) and v is True and "gripper" not in k.lower()
    )


def _tp_unmet_predicates(tp: dict[str, Any] | None) -> list[str]:
    if not isinstance(tp, dict):
        return []
    unmet: list[str] = []
    for k, v in sorted(tp.items()):
        if isinstance(v, bool) and v is False and "gripper" not in k.lower():
            unmet.append(k)
    return unmet


def sample_call_prefix_pngs(
    primitives: Any,
    call_frame_start: int,
    *,
    layout: str = DEFAULT_STAGE_FRAME_LAYOUT,
) -> tuple[list[int], list[bytes], bool, int]:
    """Sample uniformly from THIS tool call's complete ``chunk 0 -> cur`` video prefix."""
    frames = primitives.frame_slice(call_frame_start)
    n = len(frames)
    num_av = 7 if layout == "7plus1" else 8
    rel_indices: list[int] = []
    pngs: list[bytes] = []
    if n > 0:
        count = min(n, num_av)
        rel_indices = np.rint(np.linspace(0, n - 1, count)).astype(int).tolist()
        pngs.extend(_encode_rgb_png(frames[i]) for i in rel_indices)
    else:
        try:
            av = np.asarray(
                primitives.env.render_camera("agentview", height=256, width=256, depth=False),
                dtype=np.uint8,
            )
            pngs.append(_encode_rgb_png(av))
            rel_indices = [0]
        except Exception:
            pass

    has_wrist = False
    if layout == "7plus1":
        try:
            wrist = np.asarray(
                primitives.env.render_camera("wrist", height=256, width=256, depth=False),
                dtype=np.uint8,
            )
            pngs.append(_encode_rgb_png(wrist))
            has_wrist = True
        except Exception:
            has_wrist = False
    return rel_indices, pngs[:8], has_wrist, n


class StageRubricMonitor:
    """In-call RoboRubric prefix evaluator + compact calibrated window + anomaly brake."""

    def __init__(
        self,
        endpoint: str,
        output_dir: Path,
        *,
        mode: str = "dynamic",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        checkpoints: Sequence[int] | None = None,
        window_size: int = DEFAULT_WINDOW_SIZE,
        frame_layout: str = DEFAULT_STAGE_FRAME_LAYOUT,
        anchor_file: Path | None = None,
        case_id: str | None = None,
        anomaly_stop: bool = False,
        compact: bool = False,
    ) -> None:
        mode_norm = (mode or "off").strip().lower()
        if mode_norm not in ("rgen", "dynamic"):
            raise ValueError(f"Unsupported StageRubricMonitor mode: {mode!r}")
        self.mode = mode_norm
        self.endpoint = endpoint.strip()
        self.timeout_s = float(timeout_s)
        self.checkpoints = tuple(
            sorted(
                set(
                    int(c)
                    for c in (checkpoints or DEFAULT_STAGE_CHECKPOINTS)
                    if int(c) >= 1
                )
            )
        )
        self.window_size = max(1, int(window_size))
        self.frame_layout = (
            frame_layout
            if frame_layout in ("agentview8", "7plus1")
            else DEFAULT_STAGE_FRAME_LAYOUT
        )
        self.anchor_file = Path(anchor_file) if anchor_file else None
        self.case_id = case_id or os.environ.get(CASE_ID_ENV) or None
        self.anomaly_stop = bool(anomaly_stop)
        self.compact = bool(compact)
        self._opener = build_opener(ProxyHandler({}))
        self._lock = Lock()
        self._events = Path(output_dir) / "decision" / "stage_rubric_events.jsonl"
        self._events.parent.mkdir(parents=True, exist_ok=True)
        self._call_counter = 0
        self._history: list[dict[str, Any]] = []
        self._pending_entry: dict[str, Any] | None = None
        self._active_goal: str | None = None
        self._active_rubric: list[str] | None = None
        self._active_display: list[str] | None = None
        self._active_source: str | None = None
        self._active_origin: str | None = None
        self._anchor_levels_cache: list[str] | None = None

    def reset_episode(self) -> None:
        with self._lock:
            self._call_counter = 0
            self._history = []
            self._pending_entry = None
            self._active_goal = None
            self._active_rubric = None
            self._active_display = None
            self._active_source = None
            self._active_origin = None
            self._anchor_levels_cache = None

    def _log(self, event: dict[str, Any]) -> None:
        with self._events.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _get_anchor_levels(self, task_language: str) -> list[str]:
        if self._anchor_levels_cache is None:
            self._anchor_levels_cache = load_anchor_levels(
                self.anchor_file,
                case_id=self.case_id,
                task_language=task_language,
            )
        return self._anchor_levels_cache

    def start_call(
        self,
        *,
        primitives: Any,
        action_name: str,
        task_language: str,
        call_frame_start: int,
        stage_goal: str | None = None,
        stage_rubric: Sequence[str] | None = None,
        start_task_progress: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare a per-call monitoring context and chunk callback."""
        with self._lock:
            self._call_counter += 1
            call_idx = self._call_counter
            self._pending_entry = None

            if self.mode == "dynamic":
                anchor = self._get_anchor_levels(task_language)
                # Enforce English in compact/anchor mode to prevent non-ASCII rubric drift.
                req_en = bool(self.compact or self.anchor_file is not None)
                new_levels = normalize_stage_rubric(stage_rubric, require_english=req_en)
                if len(new_levels) >= 2:
                    source, effective_goal, question_spec, display_levels = build_stage_question(
                        mode="dynamic",
                        task_language=task_language,
                        stage_goal=stage_goal,
                        stage_rubric=new_levels,
                        anchor_levels=anchor,
                        require_english=req_en,
                    )
                    self._active_goal = effective_goal
                    self._active_rubric = list(new_levels)
                    self._active_display = list(display_levels)
                    self._active_source = source
                    self._active_origin = "astra_dynamic"
                elif self._active_rubric is not None and len(self._active_rubric) >= 2:
                    # Sticky reuse of prior stage rubric (zero rewrite overhead).
                    goal_override = " ".join((stage_goal or "").strip().split())
                    if req_en and goal_override and not _is_english_ascii(goal_override):
                        goal_override = ""
                    use_goal = goal_override or self._active_goal or task_language
                    _, effective_goal, question_spec, display_levels = build_stage_question(
                        mode="dynamic",
                        task_language=task_language,
                        stage_goal=use_goal,
                        stage_rubric=self._active_rubric,
                        anchor_levels=anchor,
                        require_english=req_en,
                    )
                    source = (
                        "demo1_anchor_sticky"
                        if self._active_origin == "demo1_anchor"
                        else "astra_dynamic_sticky"
                    )
                    self._active_goal = effective_goal
                    self._active_display = list(display_levels)
                    self._active_source = source
                else:
                    source, effective_goal, question_spec, display_levels = build_stage_question(
                        mode="dynamic",
                        task_language=task_language,
                        stage_goal=stage_goal,
                        stage_rubric=None,
                        anchor_levels=anchor,
                        require_english=req_en,
                    )
                    if source == "demo1_anchor":
                        self._active_goal = effective_goal
                        self._active_rubric = list(anchor)
                        self._active_display = list(display_levels)
                        self._active_source = source
                        self._active_origin = "demo1_anchor"
            else:
                source, effective_goal, question_spec, display_levels = build_stage_question(
                    mode="rgen",
                    task_language=task_language,
                    stage_goal=None,
                    stage_rubric=None,
                )
                self._active_goal = effective_goal
                self._active_display = list(display_levels)
                self._active_source = source

        state_box: dict[str, Any] = {
            "call_idx": call_idx,
            "action": action_name,
            "rubric_source": source,
            "stage_goal": effective_goal,
            "rubric": display_levels,
            "question_spec": question_spec,
            "call_frame_start": int(call_frame_start),
            "start_tp_true": _tp_true_count(start_task_progress),
            "queried_chunks": set(),
            "checkpoints": [],
            "last_ok": None,
            "max_e_in_call": 0.0,
            "chunks_executed": 0,
            "final_status": None,
            "anomaly_interrupt": None,
        }

        def on_chunk_end(
            chunk_idx: int,
            max_chunks: int,
            status: str,
            grasp_ever: bool = False,
            grasped_now: bool = False,
        ) -> str | None:
            state_box["chunks_executed"] = int(chunk_idx)
            state_box["final_status"] = status
            if status == "success":
                return None
            is_final = (status != "cap") or (chunk_idx >= max_chunks)
            should_query = (chunk_idx in self.checkpoints) or is_final
            if not should_query or chunk_idx in state_box["queried_chunks"]:
                return None
            state_box["queried_chunks"].add(chunk_idx)
            parsed = self._query_checkpoint(
                primitives=primitives,
                state_box=state_box,
                chunk_idx=chunk_idx,
                is_final=is_final,
            )
            if parsed is None:
                return None

            cur_e = float(parsed["expected"])
            prev_max_e = float(state_box["max_e_in_call"])
            if cur_e > state_box["max_e_in_call"]:
                state_box["max_e_in_call"] = cur_e

            # Unilateral real-world execution anomaly interrupt (ONLY mid-call before final chunk,
            # NEVER stops early on high progress).
            if self.anomaly_stop and not is_final and chunk_idx >= 24:
                cur_tp_true = state_box["start_tp_true"]
                try:
                    cur_tp_true = _tp_true_count(primitives.task_progress())
                except Exception:
                    pass
                tp_improved = cur_tp_true > state_box["start_tp_true"]
                if not tp_improved:
                    if prev_max_e >= 0.65 and (prev_max_e - cur_e) >= 0.30:
                        reason = "anomaly_regression"
                        state_box["anomaly_interrupt"] = {
                            "chunk": int(chunk_idx),
                            "reason": reason,
                            "prev_peak_E": round(prev_max_e, 3),
                            "cur_E": round(cur_e, 3),
                        }
                        self._log(
                            {
                                "event": "anomaly_interrupt",
                                "call_idx": state_box["call_idx"],
                                "chunk": int(chunk_idx),
                                "reason": reason,
                                "prev_peak_E": round(prev_max_e, 4),
                                "cur_E": round(cur_e, 4),
                            }
                        )
                        return reason
                    if (
                        grasp_ever
                        and (not grasped_now)
                        and cur_e < 0.45
                        and (prev_max_e - cur_e) >= 0.12
                    ):
                        reason = "anomaly_grasp_drop"
                        state_box["anomaly_interrupt"] = {
                            "chunk": int(chunk_idx),
                            "reason": reason,
                            "prev_peak_E": round(prev_max_e, 3),
                            "cur_E": round(cur_e, 3),
                        }
                        self._log(
                            {
                                "event": "anomaly_interrupt",
                                "call_idx": state_box["call_idx"],
                                "chunk": int(chunk_idx),
                                "reason": reason,
                                "prev_peak_E": round(prev_max_e, 4),
                                "cur_E": round(cur_e, 4),
                            }
                        )
                        return reason
            return None

        state_box["on_chunk_end"] = on_chunk_end
        return state_box

    def _query_checkpoint(
        self,
        *,
        primitives: Any,
        state_box: dict[str, Any],
        chunk_idx: int,
        is_final: bool,
    ) -> dict[str, Any] | None:
        rel_indices, pngs, has_wrist, total_seg_frames = sample_call_prefix_pngs(
            primitives,
            state_box["call_frame_start"],
            layout=self.frame_layout,
        )
        if not pngs:
            return None
        status_str, parsed, err, elapsed_s = query_roborubric_score(
            self._opener,
            self.endpoint,
            self.timeout_s,
            state_box["stage_goal"],
            pngs,
            state_box["question_spec"],
            has_wrist=has_wrist,
        )
        event: dict[str, Any] = {
            "call_idx": state_box["call_idx"],
            "action": state_box["action"],
            "chunk": int(chunk_idx),
            "is_final": bool(is_final),
            "mode": self.mode,
            "rubric_source": state_box["rubric_source"],
            "stage_goal": state_box["stage_goal"],
            "rubric": state_box["rubric"],
            "frame_layout": self.frame_layout,
            "segment_frames_total": total_seg_frames,
            "frame_indices": rel_indices,
            "has_wrist": has_wrist,
            "status": status_str,
            "error": err,
            "request_s": round(elapsed_s, 4),
        }
        if parsed is not None:
            event.update(
                {
                    "model": parsed.get("model"),
                    "k_levels": parsed["k_levels"],
                    "pred_grade": parsed["pred_grade"],
                    "expected": round(float(parsed["expected"]), 6),
                    "p_k": round(float(parsed["p_k"]), 6),
                    "probs": [round(float(p), 6) for p in parsed["probs"]],
                }
            )
            cp_item = {
                "c": int(chunk_idx),
                "lvl": f"{parsed['pred_grade']}/{parsed['k_levels']}",
                "E": round(float(parsed["expected"]), 4),
            }
            state_box["checkpoints"].append(cp_item)
            state_box["last_ok"] = parsed
        with self._lock:
            self._log(event)
        return parsed

    def finish_call(self, state_box: dict[str, Any], result: dict[str, Any]) -> None:
        """Finalize per-call trace and stage it for attachment in ``get_env_state``."""
        if state_box.get("final_status") == "success" or result.get("status") == "success":
            with self._lock:
                self._pending_entry = None
            return
        last_ok = state_box.get("last_ok")
        entry: dict[str, Any] = {
            "call_idx": state_box["call_idx"],
            "action": state_box["action"],
            "chunks": int(result.get("chunks", state_box.get("chunks_executed", 0))),
            "status": str(result.get("status", state_box.get("final_status", "cap"))),
            "rubric_source": state_box["rubric_source"],
            "stage_goal": state_box["stage_goal"],
            "start_tp_true": state_box.get("start_tp_true", 0),
            "trace": list(state_box["checkpoints"]),
            "last_expected": (
                round(float(last_ok["expected"]), 4) if last_ok is not None else None
            ),
            "last_pred": int(last_ok["pred_grade"]) if last_ok is not None else None,
            "last_k": int(last_ok["k_levels"]) if last_ok is not None else None,
            "last_p_k": round(float(last_ok["p_k"]), 4) if last_ok is not None else None,
            "final_probs": (
                [round(float(p), 4) for p in last_ok["probs"]]
                if last_ok is not None
                else None
            ),
        }
        if state_box.get("anomaly_interrupt") is not None:
            entry["anomaly_interrupt"] = state_box["anomaly_interrupt"]
        if not self.compact and self.mode == "dynamic":
            entry["rubric"] = list(state_box["rubric"])
        with self._lock:
            self._pending_entry = entry

    def consume_window_for_step(
        self,
        step_idx: int,
        *,
        task_progress: dict[str, Any] | None = None,
        env_success: bool | None = None,
    ) -> dict[str, Any] | None:
        """Attach ``step_idx``, push into the sliding window, and return payload for the planner."""
        with self._lock:
            if self._pending_entry is None:
                return None
            raw = dict(self._pending_entry)
            self._pending_entry = None
            raw["step"] = int(step_idx)

            cur_tp_true = _tp_true_count(task_progress)
            unmet = _tp_unmet_predicates(task_progress)
            tp_improved = cur_tp_true > int(raw.get("start_tp_true", 0))

            if self.compact:
                trace_str = " -> ".join(
                    f"c{t['c']}:{t['lvl']}({t['E']:.2f})" for t in raw["trace"]
                )
                hist_item: dict[str, Any] = {
                    "step": int(step_idx),
                    "call": raw["call_idx"],
                    "chunks": raw["chunks"],
                    "status": raw["status"],
                    "src": raw["rubric_source"],
                    "goal": raw["stage_goal"],
                    "trace": trace_str,
                    "p_k": raw["last_p_k"],
                }
                if "anomaly_interrupt" in raw:
                    hist_item["anomaly_interrupt"] = raw["anomaly_interrupt"]
            else:
                hist_item = {
                    "step": int(step_idx),
                    "call_idx": raw["call_idx"],
                    "action": raw["action"],
                    "chunks": raw["chunks"],
                    "rubric_source": raw["rubric_source"],
                    "stage_goal": raw["stage_goal"],
                    "trace": raw["trace"],
                    "final_probs": raw["final_probs"],
                }
                if "rubric" in raw:
                    hist_item["rubric"] = raw["rubric"]

            self._history.append(hist_item)
            if len(self._history) > self.window_size:
                self._history = self._history[-self.window_size :]

            payload: dict[str, Any] = {
                "mode": self.mode,
                "frame_prefix": "current_rldx_call_chunk_0_to_c",
                "window_size": self.window_size,
                "recent_rldx_calls": list(self._history),
            }
            if self.compact:
                if self._active_display:
                    payload["active_rubric"] = list(self._active_display)
                # Truth-grounded calibration check: prevent visual over-optimism when
                # simulator predicates are still unmet.
                last_e = raw.get("last_expected")
                last_pred = raw.get("last_pred")
                last_k = raw.get("last_k")
                if (
                    env_success is False
                    and (not tp_improved)
                    and unmet
                    and last_e is not None
                    and (last_e >= 0.80 or (last_pred is not None and last_pred == last_k))
                ):
                    payload["calibration_note"] = (
                        f"Visual score reached high level ({last_pred}/{last_k}, E={last_e:.2f}) "
                        f"but simulator task_progress STILL has unmet predicates {unmet}. "
                        "Do NOT assume the sub-goal succeeded; inspect wrist/agentview closely "
                        "(e.g., faucet flow, contact duration, door/button latch, placement bounds) "
                        "and adjust pose or use localized manual primitives if repeated VLA calls stall."
                    )
                if "anomaly_interrupt" in raw:
                    payload["interrupt_note"] = (
                        f"VLA was halted early at chunk {raw['anomaly_interrupt']['chunk']} "
                        f"({raw['anomaly_interrupt']['reason']}) to prevent further scene disruption. "
                        "Inspect the latest images and recover cleanly before resuming."
                    )
            elif self.mode == "rgen":
                payload["rubric"] = [
                    ROBOREWARD_DEFAULT_CRITERIA[str(i)] for i in range(1, 6)
                ]
            return payload


def make_dynamic_rldx_tools(
    primitives: Any, *, sticky_optional: bool = False
) -> tuple[Tool, Tool]:
    """Create ``rldx_skill`` and ``rldx_arm`` tools accepting focused English stage rubric inputs."""

    if sticky_optional:
        @tool(name="rldx_skill", exclude=("use_prompt",))
        def rldx_skill_sticky(
            base_clip: float | None = None,
            max_chunks: int = 70,
            use_prompt=None,
            *,
            prompt: str,
            stage_goal: Annotated[
                str | None,
                Field(
                    description=(
                        "OPTIONAL (sticky): English macro sub-goal ONLY when entering a NEW stage "
                        "(e.g., after a task_progress predicate flips True). Omit/null to reuse "
                        "the current active stage rubric without overhead."
                    ),
                ),
            ] = None,
            stage_rubric: Annotated[
                list[str] | None,
                Field(
                    max_length=6,
                    description=(
                        "OPTIONAL (sticky): 3-5 ordered ENGLISH macro visual progress levels (L1->LK) "
                        "ONLY when switching to a NEW stage. Use coarse, clearly visible object states "
                        "(never 2cm micro-alignments). Omit/null to reuse the active rubric."
                    ),
                ),
            ] = None,
            force_reset: bool = False,
            n_action_steps: int = 8,
            settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
            settle_eps: float = 0.012,
        ) -> ToolResult:
            """RLDX VLA closed-loop skill — FULL base motion allowed. Pass the complete live task_language verbatim in `prompt`. `stage_goal` and `stage_rubric` are sticky/optional: omit them on consecutive calls within the same stage to reuse the active macro rubric, and only update them in English when transitioning to a new macro stage.

            Args:
                prompt: Complete live task_language, copied verbatim (never split or paraphrase)
                stage_goal: Optional English macro sub-goal (set only when switching stages; null reuses active)
                stage_rubric: Optional 3-5 ordered English macro visual states (set only when switching stages; null reuses active)
                base_clip: Base motion magnitude cap (default null = no clamp)
                max_chunks: Action-chunk budget (default 70; Target50 runtime locks RLDX_MAX_CHUNKS=40)
                force_reset: Force VLA frame history reset (default False)
                n_action_steps: Actions per VLA chunk (default 8)
                settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
                settle_eps: Settle position tolerance, m (default 0.012)
            """
            data = primitives.run_rldx_skill(
                base_clip,
                max_chunks,
                use_prompt,
                prompt,
                force_reset,
                n_action_steps,
                settle_patience,
                settle_eps,
                stage_goal=stage_goal,
                stage_rubric=stage_rubric,
            )
            return ToolResult(data=data)

        @tool(name="rldx_arm", exclude=("use_prompt",))
        def rldx_arm_sticky(
            base_clip: float | None = 0.1,
            max_chunks: int = 70,
            use_prompt=None,
            *,
            prompt: str,
            stage_goal: Annotated[
                str | None,
                Field(
                    description=(
                        "OPTIONAL (sticky): English macro sub-goal ONLY when entering a NEW stage; "
                        "omit/null to reuse active rubric."
                    ),
                ),
            ] = None,
            stage_rubric: Annotated[
                list[str] | None,
                Field(
                    max_length=6,
                    description=(
                        "OPTIONAL (sticky): 3-5 ordered ENGLISH macro visual levels ONLY when "
                        "switching stages; omit/null to reuse active rubric."
                    ),
                ),
            ] = None,
            force_reset: bool = False,
            n_action_steps: int = 8,
            settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
            settle_eps: float = 0.012,
        ) -> ToolResult:
            """RLDX VLA closed-loop skill — base CLAMPED to small motions (base_clip=0.1 default). Pass the complete live task_language verbatim in `prompt`. `stage_goal` and `stage_rubric` are sticky/optional (omit to reuse active macro rubric).

            Args:
                prompt: Complete live task_language, copied verbatim (never split or paraphrase)
                stage_goal: Optional English macro sub-goal (omit/null to reuse active)
                stage_rubric: Optional 3-5 ordered English macro visual states (omit/null to reuse active)
                base_clip: Base motion magnitude cap (default 0.1 = small)
                max_chunks: Action-chunk budget (default 70; Target50 runtime locks RLDX_MAX_CHUNKS=40)
                force_reset: Force VLA frame history reset (default False)
                n_action_steps: Actions per VLA chunk (default 8)
                settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
                settle_eps: Settle position tolerance, m (default 0.012)
            """
            data = primitives.run_rldx_skill(
                base_clip,
                max_chunks,
                use_prompt,
                prompt,
                force_reset,
                n_action_steps,
                settle_patience,
                settle_eps,
                stage_goal=stage_goal,
                stage_rubric=stage_rubric,
            )
            return ToolResult(data=data)

        return rldx_skill_sticky, rldx_arm_sticky

    @tool(name="rldx_skill", exclude=("use_prompt",))
    def rldx_skill(
        base_clip: float | None = None,
        max_chunks: int = 70,
        use_prompt=None,
        *,
        prompt: str,
        stage_goal: Annotated[
            str,
            Field(
                min_length=4,
                description=(
                    "Concise description of the immediate sub-goal/stage targeted by THIS "
                    "40-chunk VLA call (focused on the currently unmet task_progress predicate)."
                ),
            ),
        ],
        stage_rubric: Annotated[
            list[str],
            Field(
                min_length=2,
                max_length=6,
                description=(
                    "3 to 5 ordered, visually observable progress levels (lowest to highest) "
                    "focused specifically on THIS stage_goal, from current state (L1) to "
                    "completing this stage (LK). Use concrete object states and spatial relations."
                ),
            ),
        ],
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ) -> ToolResult:
        """RLDX VLA closed-loop skill — FULL base motion allowed. The VLA drives both arm and mobile base. Pass the complete live task_language verbatim in `prompt`; ALSO provide a focused `stage_goal` and ordered `stage_rubric` (3-5 observable progress levels) so RoboRubric-4B can monitor this 40-chunk execution prefix and report fine-grained visual progress back to you.

        Args:
            prompt: Complete live task_language, copied verbatim (never split or paraphrase)
            stage_goal: Concise immediate sub-goal targeted right now (aligned to unmet task_progress)
            stage_rubric: Ordered list of 3-5 visually observable states from current state (L1) to stage completion (LK)
            base_clip: Base motion magnitude cap (default null = no clamp)
            max_chunks: Action-chunk budget (default 70; Target50 runtime locks RLDX_MAX_CHUNKS=40)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        data = primitives.run_rldx_skill(
            base_clip,
            max_chunks,
            use_prompt,
            prompt,
            force_reset,
            n_action_steps,
            settle_patience,
            settle_eps,
            stage_goal=stage_goal,
            stage_rubric=stage_rubric,
        )
        return ToolResult(data=data)

    @tool(name="rldx_arm", exclude=("use_prompt",))
    def rldx_arm(
        base_clip: float | None = 0.1,
        max_chunks: int = 70,
        use_prompt=None,
        *,
        prompt: str,
        stage_goal: Annotated[
            str,
            Field(
                min_length=4,
                description=(
                    "Concise description of the immediate sub-goal/stage targeted by THIS "
                    "base-clamped VLA call."
                ),
            ),
        ],
        stage_rubric: Annotated[
            list[str],
            Field(
                min_length=2,
                max_length=6,
                description=(
                    "3 to 5 ordered, visually observable progress levels (lowest to highest) "
                    "focused specifically on THIS stage_goal, from current state (L1) to "
                    "completing this stage (LK)."
                ),
            ),
        ],
        force_reset: bool = False,
        n_action_steps: int = 8,
        settle_patience: int = int(os.environ.get("RLDX_SETTLE_PATIENCE", 999)),
        settle_eps: float = 0.012,
    ) -> ToolResult:
        """RLDX VLA closed-loop skill — base CLAMPED to small motions (base_clip=0.1 default). Pass the complete live task_language verbatim in `prompt`; ALSO provide a focused `stage_goal` and ordered `stage_rubric` (3-5 observable progress levels) so RoboRubric-4B can monitor this 40-chunk execution prefix and report fine-grained visual progress back to you.

        Args:
            prompt: Complete live task_language, copied verbatim (never split or paraphrase)
            stage_goal: Concise immediate sub-goal targeted right now
            stage_rubric: Ordered list of 3-5 visually observable states from current state (L1) to stage completion (LK)
            base_clip: Base motion magnitude cap (default 0.1 = small)
            max_chunks: Action-chunk budget (default 70; Target50 runtime locks RLDX_MAX_CHUNKS=40)
            force_reset: Force VLA frame history reset (default False)
            n_action_steps: Actions per VLA chunk (default 8)
            settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
            settle_eps: Settle position tolerance, m (default 0.012)
        """
        data = primitives.run_rldx_skill(
            base_clip,
            max_chunks,
            use_prompt,
            prompt,
            force_reset,
            n_action_steps,
            settle_patience,
            settle_eps,
            stage_goal=stage_goal,
            stage_rubric=stage_rubric,
        )
        return ToolResult(data=data)

    return rldx_skill, rldx_arm
