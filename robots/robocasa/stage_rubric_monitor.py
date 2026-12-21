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

"""Stage-specific RoboRubric progress monitor for ``rldx_skill`` / ``rldx_arm``.

Evaluates in-call ``chunk 0 -> c`` video prefixes (``7plus1`` agentview + wrist
or ``agentview8``) against a frozen RoboRubric-4B ``/v1/systemone`` endpoint
without simulator rollback:

- ``rgen`` mode: generic 5-level RoboReward rubric.
- ``dynamic`` mode: optional 1-demo anchor macro rubric with sticky optional
  English stage updates (or per-call required rubrics when ``compact=False``
  and ``anchor_file=None``).
- Compact deduped sliding window with truth-grounded ``calibration_note``.
- Unilateral mid-call execution anomaly brake (``anomaly_regression`` and
  ``anomaly_grasp_drop``) that never stops early on high visual progress.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Annotated, Any
from urllib.request import ProxyHandler, build_opener

from pydantic import Field

from robots.robocasa.prompts.stage_rubric import (
    CALIBRATION_NOTE_TEMPLATE,
    CUSTOM_SCORE_INSTRUCTIONS,
    INTERRUPT_NOTE_TEMPLATE,
    PER_CALL_STAGE_GOAL_DESC,
    PER_CALL_STAGE_RUBRIC_DESC,
    ROBOREWARD_DEFAULT_CRITERIA,
    ROBOREWARD_DEFAULT_INSTRUCTIONS,
    STICKY_STAGE_GOAL_DESC,
    STICKY_STAGE_RUBRIC_DESC,
    build_dynamic_rldx_tool_doc,
)
from robots.robocasa.roborubric_client import (
    CASE_ID_ENV,
    DEFAULT_TIMEOUT_S,
    _encode_rgb_png,
    load_anchor_levels,
    query_roborubric_score,
)
from robots.robocasa.stage_rubric_config import (
    DEFAULT_STAGE_CHECKPOINTS,
    DEFAULT_STAGE_FRAME_LAYOUT,
    DEFAULT_WINDOW_SIZE,
    STAGE_RUBRIC_ANCHOR_FILE_ENV,
    STAGE_RUBRIC_ANOMALY_STOP_ENV,
    STAGE_RUBRIC_CHECKPOINTS_ENV,
    STAGE_RUBRIC_COMPACT_ENV,
    STAGE_RUBRIC_ENDPOINT_ENV,
    STAGE_RUBRIC_FRAME_LAYOUT_ENV,
    STAGE_RUBRIC_MODE_ENV,
    STAGE_RUBRIC_TIMEOUT_ENV,
    STAGE_RUBRIC_WINDOW_SIZE_ENV,
    StageRubricConfig,
    parse_checkpoints,
)
from rpent.tools import Tool, ToolResult
from rpent.tools.base import tool
from rpent.utils.logging import get_logger

logger = get_logger("stage_rubric_monitor")

__all__ = [
    "DEFAULT_STAGE_CHECKPOINTS",
    "DEFAULT_STAGE_FRAME_LAYOUT",
    "DEFAULT_WINDOW_SIZE",
    "STAGE_RUBRIC_ANCHOR_FILE_ENV",
    "STAGE_RUBRIC_ANOMALY_STOP_ENV",
    "STAGE_RUBRIC_CHECKPOINTS_ENV",
    "STAGE_RUBRIC_COMPACT_ENV",
    "STAGE_RUBRIC_ENDPOINT_ENV",
    "STAGE_RUBRIC_FRAME_LAYOUT_ENV",
    "STAGE_RUBRIC_MODE_ENV",
    "STAGE_RUBRIC_TIMEOUT_ENV",
    "STAGE_RUBRIC_WINDOW_SIZE_ENV",
    "StageRubricConfig",
    "StageRubricMonitor",
    "build_stage_question",
    "load_anchor_levels",
    "make_dynamic_rldx_tools",
    "normalize_stage_rubric",
    "parse_checkpoints",
    "sample_call_prefix_pngs",
]

_LEADING_NUM_RE = re.compile(r"^\s*(?:L(?:evel)?\s*)?\d+\s*[:\-.)]\s*", re.IGNORECASE)

_ANOMALY_MIN_CHUNK = 24
_ANOMALY_REGRESSION_MIN_PEAK = 0.65
_ANOMALY_REGRESSION_MIN_DROP = 0.30
_ANOMALY_DROP_MAX_E = 0.45
_ANOMALY_DROP_MIN_DROP = 0.12
_CALIBRATION_HIGH_E = 0.80


def _is_english_ascii(text: str) -> bool:
    if not text:
        return False
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    # Allow minor punctuation (e.g. smart quotes/arrows), reject CJK / non-English rubrics.
    return (non_ascii / max(1, len(text))) < 0.05


def _clean_goal_text(goal: str | None, *, require_english: bool = False) -> str:
    cleaned = " ".join((goal or "").strip().split())
    if require_english and cleaned and not _is_english_ascii(cleaned):
        return ""
    return cleaned


def _build_custom_question(
    levels: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    criteria = {str(i + 1): f"{i + 1} - {desc}" for i, desc in enumerate(levels)}
    q_spec = {
        "type": "score",
        "instructions": CUSTOM_SCORE_INSTRUCTIONS,
        "criteria": criteria,
    }
    display = [f"L{i + 1}: {desc}" for i, desc in enumerate(levels)]
    return q_spec, display


def normalize_stage_rubric(
    options: Sequence[str] | None, *, require_english: bool = False
) -> list[str]:
    """Clean planner-authored ordered rubric options into 2..8 crisp descriptions.

    Args:
        options: Raw level strings supplied by the planner.
        require_english: If ``True``, reject rubrics containing non-ASCII text.

    Returns:
        Normalized level descriptions (length 2..8), or an empty list if invalid.
    """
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
    """Build the RoboRubric ``/v1/systemone`` question spec for a VLA call.

    Args:
        mode: Monitoring mode (``"dynamic"`` or ``"rgen"``).
        task_language: Complete live task instruction.
        stage_goal: Optional planner-supplied sub-goal.
        stage_rubric: Optional planner-supplied ordered rubric levels.
        anchor_levels: Optional preloaded 1-demo macro rubric levels.
        require_english: Enforce ASCII English validation on dynamic inputs.

    Returns:
        Tuple ``(rubric_source, effective_goal, question_spec, display_levels)``.
    """
    if mode == "dynamic":
        levels = normalize_stage_rubric(stage_rubric, require_english=require_english)
        if len(levels) >= 2:
            q_spec, display = _build_custom_question(levels)
            goal = (
                _clean_goal_text(stage_goal, require_english=require_english)
                or task_language
            )
            return "astra_dynamic", goal, q_spec, display
        if anchor_levels and len(anchor_levels) >= 2:
            q_spec, display = _build_custom_question(anchor_levels)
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


def _tp_true_count(tp: dict[str, Any] | None) -> int:
    if not isinstance(tp, dict):
        return 0
    return sum(
        1
        for key, val in tp.items()
        if isinstance(val, bool) and val is True and "gripper" not in key.lower()
    )


def _tp_unmet_predicates(tp: dict[str, Any] | None) -> list[str]:
    if not isinstance(tp, dict):
        return []
    return [
        key
        for key, val in sorted(tp.items())
        if isinstance(val, bool) and val is False and "gripper" not in key.lower()
    ]


def sample_call_prefix_pngs(
    primitives: Any,
    call_frame_start: int,
    *,
    layout: str = DEFAULT_STAGE_FRAME_LAYOUT,
) -> tuple[list[int], list[bytes], bool, int]:
    """Sample uniformly from the current VLA call's ``chunk 0 -> cur`` video prefix.

    Args:
        primitives: RoboCasa primitives instance exposing ``frame_slice`` and ``env``.
        call_frame_start: Frame index recorded at the start of the VLA call.
        layout: ``"7plus1"`` (7 agentview + 1 live wrist) or ``"agentview8"``.

    Returns:
        Tuple ``(relative_indices, png_bytes, has_wrist, total_segment_frames)``.
    """
    import numpy as np

    frames = primitives.frame_slice(call_frame_start)
    total = len(frames)
    num_av = 7 if layout == "7plus1" else 8
    rel_indices: list[int] = []
    pngs: list[bytes] = []
    if total > 0:
        count = min(total, num_av)
        rel_indices = np.rint(np.linspace(0, total - 1, count)).astype(int).tolist()
        pngs.extend(_encode_rgb_png(frames[i]) for i in rel_indices)
    else:
        try:
            av = np.asarray(
                primitives.env.render_camera(
                    "agentview", height=256, width=256, depth=False
                ),
                dtype=np.uint8,
            )
            pngs.append(_encode_rgb_png(av))
            rel_indices = [0]
        except Exception as exc:
            logger.debug(
                "Fallback agentview render failed during prefix sampling: %s", exc
            )

    has_wrist = False
    if layout == "7plus1":
        try:
            wrist = np.asarray(
                primitives.env.render_camera(
                    "wrist", height=256, width=256, depth=False
                ),
                dtype=np.uint8,
            )
            pngs.append(_encode_rgb_png(wrist))
            has_wrist = True
        except Exception as exc:
            logger.debug("Wrist camera render unavailable for 7plus1 layout: %s", exc)
            has_wrist = False
    return rel_indices, pngs[:8], has_wrist, total


class StageRubricMonitor:
    """In-call RoboRubric prefix evaluator, compact calibrated window, and anomaly brake."""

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
        """Initialize the stage rubric monitor.

        Args:
            endpoint: RoboRubric ``/v1/systemone`` endpoint URL.
            output_dir: Episode output directory where telemetry JSONL is written.
            mode: Monitoring mode (``"rgen"`` or ``"dynamic"``).
            timeout_s: Per-request HTTP timeout in seconds.
            checkpoints: Chunk indices to evaluate mid-call.
            window_size: Sliding window size of recent VLA calls.
            frame_layout: ``"7plus1"`` or ``"agentview8"``.
            anchor_file: Optional 1-demo anchor rubric JSONL path.
            case_id: Optional case identifier for anchor lookup.
            anomaly_stop: Enable unilateral mid-call anomaly early-stop.
            compact: Enable compact deduped window and truth-grounded calibration.

        Raises:
            ValueError: If ``mode`` is not ``"rgen"`` or ``"dynamic"`` or if
                any configuration value fails validation.
        """
        resolved_mode = (mode or "off").strip().lower()
        if resolved_mode not in ("rgen", "dynamic"):
            raise ValueError(f"Unsupported StageRubricMonitor mode: {mode!r}")

        config = StageRubricConfig(
            mode=resolved_mode,
            endpoint=endpoint,
            timeout_s=timeout_s,
            checkpoints=tuple(checkpoints)
            if checkpoints is not None
            else DEFAULT_STAGE_CHECKPOINTS,
            window_size=window_size,
            frame_layout=frame_layout,
            anchor_file=anchor_file,
            case_id=case_id or os.environ.get(CASE_ID_ENV) or None,
            anomaly_stop=anomaly_stop,
            compact=compact,
        )
        self._init_from_config(config, output_dir)

    @classmethod
    def from_config(
        cls, config: StageRubricConfig, output_dir: Path
    ) -> StageRubricMonitor:
        """Construct a :class:`StageRubricMonitor` from a validated config.

        Args:
            config: Validated :class:`StageRubricConfig` with ``enabled=True``.
            output_dir: Episode output directory where telemetry JSONL is written.

        Returns:
            Configured :class:`StageRubricMonitor` instance.

        Raises:
            ValueError: If ``config.enabled`` is ``False``.
        """
        if not config.enabled:
            raise ValueError(
                f"Cannot initialize StageRubricMonitor with disabled config: {config!r}"
            )
        monitor = cls.__new__(cls)
        monitor._init_from_config(config, output_dir)
        return monitor

    def _init_from_config(self, config: StageRubricConfig, output_dir: Path) -> None:
        self.config = config
        self.mode = config.mode
        self.endpoint = config.endpoint
        self.timeout_s = config.timeout_s
        self.checkpoints = config.checkpoints
        self.window_size = config.window_size
        self.frame_layout = config.frame_layout
        self.anchor_file = config.anchor_file
        self.case_id = config.case_id
        self.anomaly_stop = config.anomaly_stop
        self.compact = config.compact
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
        """Clear per-episode history, sticky rubric state, and anchor cache."""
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

    def _resolve_call_rubric(
        self,
        task_language: str,
        stage_goal: str | None,
        stage_rubric: Sequence[str] | None,
    ) -> tuple[str, str, dict[str, Any], list[str]]:
        if self.mode != "dynamic":
            source, effective_goal, question_spec, display_levels = (
                build_stage_question(
                    mode="rgen",
                    task_language=task_language,
                    stage_goal=None,
                    stage_rubric=None,
                )
            )
            self._active_goal = effective_goal
            self._active_display = list(display_levels)
            self._active_source = source
            return source, effective_goal, question_spec, display_levels

        anchor = self._get_anchor_levels(task_language)
        req_en = self.config.sticky_optional
        new_levels = normalize_stage_rubric(stage_rubric, require_english=req_en)
        if len(new_levels) >= 2:
            source, effective_goal, question_spec, display_levels = (
                build_stage_question(
                    mode="dynamic",
                    task_language=task_language,
                    stage_goal=stage_goal,
                    stage_rubric=new_levels,
                    anchor_levels=anchor,
                    require_english=req_en,
                )
            )
            self._active_goal = effective_goal
            self._active_rubric = list(new_levels)
            self._active_display = list(display_levels)
            self._active_source = source
            self._active_origin = "astra_dynamic"
            return source, effective_goal, question_spec, display_levels

        if self._active_rubric is not None and len(self._active_rubric) >= 2:
            goal_override = _clean_goal_text(stage_goal, require_english=req_en)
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
            return source, effective_goal, question_spec, display_levels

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
        return source, effective_goal, question_spec, display_levels

    def _maybe_anomaly_interrupt(
        self,
        *,
        primitives: Any,
        state_box: dict[str, Any],
        chunk_idx: int,
        cur_e: float,
        prev_max_e: float,
        grasp_ever: bool,
        grasped_now: bool,
    ) -> str | None:
        """Check unilateral mid-call anomaly brake conditions."""
        cur_tp_true = state_box["start_tp_true"]
        try:
            cur_tp_true = _tp_true_count(primitives.task_progress())
        except Exception as exc:
            logger.debug("task_progress() unavailable during anomaly check: %s", exc)
        if cur_tp_true > state_box["start_tp_true"]:
            return None

        reason: str | None = None
        if (
            prev_max_e >= _ANOMALY_REGRESSION_MIN_PEAK
            and (prev_max_e - cur_e) >= _ANOMALY_REGRESSION_MIN_DROP
        ):
            reason = "anomaly_regression"
        elif (
            grasp_ever
            and not grasped_now
            and cur_e < _ANOMALY_DROP_MAX_E
            and (prev_max_e - cur_e) >= _ANOMALY_DROP_MIN_DROP
        ):
            reason = "anomaly_grasp_drop"

        if reason is None:
            return None

        state_box["anomaly_interrupt"] = {
            "chunk": int(chunk_idx),
            "reason": reason,
            "prev_peak_E": round(prev_max_e, 3),
            "cur_E": round(cur_e, 3),
        }
        with self._lock:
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
        """Prepare a per-call monitoring context and chunk-end callback.

        Args:
            primitives: RoboCasa primitives instance for frame and progress reads.
            action_name: Tool name (``"rldx_skill"`` or ``"rldx_arm"``).
            task_language: Complete live task instruction.
            call_frame_start: Recorded frame cursor at call entry.
            stage_goal: Optional planner-supplied sub-goal.
            stage_rubric: Optional planner-supplied rubric levels.
            start_task_progress: ``task_progress`` snapshot before the VLA call.

        Returns:
            Mutable per-call state dictionary containing ``"on_chunk_end"``.
        """
        with self._lock:
            self._call_counter += 1
            call_idx = self._call_counter
            self._pending_entry = None
            source, effective_goal, question_spec, display_levels = (
                self._resolve_call_rubric(task_language, stage_goal, stage_rubric)
            )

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

            if self.anomaly_stop and not is_final and chunk_idx >= _ANOMALY_MIN_CHUNK:
                return self._maybe_anomaly_interrupt(
                    primitives=primitives,
                    state_box=state_box,
                    chunk_idx=chunk_idx,
                    cur_e=cur_e,
                    prev_max_e=prev_max_e,
                    grasp_ever=grasp_ever,
                    grasped_now=grasped_now,
                )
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
            state_box["checkpoints"].append(
                {
                    "c": int(chunk_idx),
                    "lvl": f"{parsed['pred_grade']}/{parsed['k_levels']}",
                    "E": round(float(parsed["expected"]), 4),
                }
            )
            state_box["last_ok"] = parsed
        with self._lock:
            self._log(event)
        return parsed

    def finish_call(self, state_box: dict[str, Any], result: dict[str, Any]) -> None:
        """Finalize per-call trace and stage it for attachment in ``get_env_state``.

        Args:
            state_box: Per-call state dictionary returned by :meth:`start_call`.
            result: Raw dictionary returned by ``RLDXSkill.run``.
        """
        if (
            state_box.get("final_status") == "success"
            or result.get("status") == "success"
        ):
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
            "last_p_k": round(float(last_ok["p_k"]), 4)
            if last_ok is not None
            else None,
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
        """Attach ``step_idx``, push to the sliding window, and return planner payload.

        Args:
            step_idx: Recorded environment step index.
            task_progress: Latest simulator ``task_progress`` predicate dict.
            env_success: Latest simulator ``success`` flag.

        Returns:
            ``roborubric_window`` dictionary when a VLA call just completed,
            otherwise ``None``.
        """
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
                last_e = raw.get("last_expected")
                last_pred = raw.get("last_pred")
                last_k = raw.get("last_k")
                if (
                    env_success is False
                    and not tp_improved
                    and unmet
                    and last_e is not None
                    and (
                        last_e >= _CALIBRATION_HIGH_E
                        or (last_pred is not None and last_pred == last_k)
                    )
                ):
                    payload["calibration_note"] = CALIBRATION_NOTE_TEMPLATE.format(
                        last_pred=last_pred,
                        last_k=last_k,
                        last_e=last_e,
                        unmet=unmet,
                    )
                if "anomaly_interrupt" in raw:
                    payload["interrupt_note"] = INTERRUPT_NOTE_TEMPLATE.format(
                        chunk=raw["anomaly_interrupt"]["chunk"],
                        reason=raw["anomaly_interrupt"]["reason"],
                    )
            elif self.mode == "rgen":
                payload["rubric"] = [
                    ROBOREWARD_DEFAULT_CRITERIA[str(i)] for i in range(1, 6)
                ]
            return payload


def _build_dynamic_rldx_tool(
    primitives: Any,
    *,
    name: str,
    default_base_clip: float | None,
    sticky_optional: bool,
) -> Tool:
    default_settle_patience = int(os.environ.get("RLDX_SETTLE_PATIENCE", "999"))
    doc = build_dynamic_rldx_tool_doc(
        is_arm_only=default_base_clip is not None,
        sticky_optional=sticky_optional,
    )

    if sticky_optional:

        def _handler(
            base_clip: float | None = default_base_clip,
            max_chunks: int = 70,
            use_prompt: Any = None,
            *,
            prompt: str,
            stage_goal: Annotated[
                str | None, Field(description=STICKY_STAGE_GOAL_DESC)
            ] = None,
            stage_rubric: Annotated[
                list[str] | None,
                Field(max_length=6, description=STICKY_STAGE_RUBRIC_DESC),
            ] = None,
            force_reset: bool = False,
            n_action_steps: int = 8,
            settle_patience: int = default_settle_patience,
            settle_eps: float = 0.012,
        ) -> ToolResult:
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

    else:

        def _handler(
            base_clip: float | None = default_base_clip,
            max_chunks: int = 70,
            use_prompt: Any = None,
            *,
            prompt: str,
            stage_goal: Annotated[
                str, Field(min_length=4, description=PER_CALL_STAGE_GOAL_DESC)
            ],
            stage_rubric: Annotated[
                list[str],
                Field(
                    min_length=2,
                    max_length=6,
                    description=PER_CALL_STAGE_RUBRIC_DESC,
                ),
            ],
            force_reset: bool = False,
            n_action_steps: int = 8,
            settle_patience: int = default_settle_patience,
            settle_eps: float = 0.012,
        ) -> ToolResult:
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

    _handler.__name__ = name
    _handler.__doc__ = doc
    return tool(name=name, exclude=("use_prompt",))(_handler)


def make_dynamic_rldx_tools(
    primitives: Any, *, sticky_optional: bool = False
) -> tuple[Tool, Tool]:
    """Create ``rldx_skill`` and ``rldx_arm`` tools accepting stage rubric inputs.

    Args:
        primitives: RoboCasa primitives instance exposing ``run_rldx_skill``.
        sticky_optional: If ``True``, ``stage_goal`` and ``stage_rubric`` are
            optional/sticky; if ``False``, they are required on every call.

    Returns:
        Tuple ``(rldx_skill_tool, rldx_arm_tool)``.
    """
    return (
        _build_dynamic_rldx_tool(
            primitives,
            name="rldx_skill",
            default_base_clip=None,
            sticky_optional=sticky_optional,
        ),
        _build_dynamic_rldx_tool(
            primitives,
            name="rldx_arm",
            default_base_clip=0.1,
            sticky_optional=sticky_optional,
        ),
    )
