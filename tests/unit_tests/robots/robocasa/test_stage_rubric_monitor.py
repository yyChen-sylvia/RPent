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

"""Offline unit tests for StageRubricMonitor (v2.1), config, prompts, and eval utils."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from robots.robocasa import toolkit as robocasa_toolkit
from robots.robocasa.prompts.evaluate import system_prompt
from robots.robocasa.prompts.stage_rubric import stage_rubric_prompt_section
from robots.robocasa.roborubric_client import (
    CASE_ID_ENV,
    _encode_rgb_png,
    load_anchor_levels,
    load_rubric_entry,
    query_roborubric_score,
)
from robots.robocasa.stage_rubric_config import (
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
from robots.robocasa.stage_rubric_monitor import (
    StageRubricMonitor,
    build_stage_question,
    make_dynamic_rldx_tools,
    normalize_stage_rubric,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.prompt.utils import format_prompt
from rpent.utils import templates
from scripts.roborubric.audit_stage_rubric import (
    compute_arm_stats,
    exact_mcnemar_pvalue,
    load_arm,
)
from scripts.roborubric.run_stage_rubric_eval import load_composite_seen_cases
from scripts.roborubric.run_stage_rubric_eval import main as eval_main


class _FakeEnv:
    def render_camera(
        self,
        camera_name: str,
        height: int = 256,
        width: int = 256,
        depth: bool = False,
    ):
        return np.zeros((height, width, 3), dtype=np.uint8)


class _FakePrimitives:
    def __init__(self) -> None:
        self.env = _FakeEnv()
        self._frames = [
            np.full((64, 64, 3), i % 256, dtype=np.uint8) for i in range(400)
        ]
        self.calls: list[dict] = []

    def frame_slice(self, start: int):
        return list(self._frames[start:])

    def run_rldx_skill(
        self,
        base_clip,
        max_chunks,
        use_prompt,
        prompt,
        force_reset,
        n_action_steps,
        settle_patience,
        settle_eps,
        stage_goal=None,
        stage_rubric=None,
    ):
        self.calls.append(
            {
                "base_clip": base_clip,
                "prompt": prompt,
                "stage_goal": stage_goal,
                "stage_rubric": stage_rubric,
            }
        )
        return {"ok": True, "chunks": 40, "status": "cap"}


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _FakeOpener:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.last_request = None

    def open(self, request, timeout=None):
        self.last_request = request
        return _FakeResponse(json.dumps(self.payload).encode("utf-8"))


def test_stage_rubric_config_from_env_and_validation(tmp_path: Path) -> None:
    default_cfg = StageRubricConfig.from_env({})
    assert default_cfg.mode == "off"
    assert default_cfg.enabled is False
    assert default_cfg.sticky_optional is False

    anchor_path = tmp_path / "anchors.jsonl"
    env = {
        STAGE_RUBRIC_MODE_ENV: "dynamic",
        STAGE_RUBRIC_ENDPOINT_ENV: "http://127.0.0.1:18181/v1/systemone",
        STAGE_RUBRIC_TIMEOUT_ENV: "12.5",
        STAGE_RUBRIC_CHECKPOINTS_ENV: "28, 15, 28",
        STAGE_RUBRIC_WINDOW_SIZE_ENV: "4",
        STAGE_RUBRIC_FRAME_LAYOUT_ENV: "7plus1",
        STAGE_RUBRIC_ANCHOR_FILE_ENV: str(anchor_path),
        STAGE_RUBRIC_ANOMALY_STOP_ENV: "1",
        STAGE_RUBRIC_COMPACT_ENV: "1",
        CASE_ID_ENV: "case07",
    }
    cfg = StageRubricConfig.from_env(env)
    assert cfg.enabled is True
    assert cfg.sticky_optional is True
    assert cfg.checkpoints == (15, 28)
    assert cfg.timeout_s == 12.5
    assert cfg.anchor_file == anchor_path
    assert cfg.case_id == "case07"
    assert StageRubricConfig.from_env(cfg.to_env()) == cfg

    for bad_env in (
        {STAGE_RUBRIC_MODE_ENV: "invalid_mode"},
        {STAGE_RUBRIC_TIMEOUT_ENV: "-5"},
        {STAGE_RUBRIC_TIMEOUT_ENV: "abc"},
        {STAGE_RUBRIC_WINDOW_SIZE_ENV: "0"},
        {STAGE_RUBRIC_FRAME_LAYOUT_ENV: "invalid_layout"},
        {STAGE_RUBRIC_CHECKPOINTS_ENV: "0,15"},
        {STAGE_RUBRIC_CHECKPOINTS_ENV: "not_an_int"},
        {STAGE_RUBRIC_COMPACT_ENV: "maybe"},
        {STAGE_RUBRIC_ANOMALY_STOP_ENV: "2"},
    ):
        with pytest.raises(ValueError):
            StageRubricConfig.from_env(bad_env)


def test_optional_imports_succeed_without_pillow() -> None:
    code = """
import sys
sys.modules["PIL"] = None
sys.modules["PIL.Image"] = None
import robots.robocasa.roborubric_client
import robots.robocasa.stage_rubric_config
import robots.robocasa.prompts.stage_rubric
import robots.robocasa.prompts.evaluate
import robots.robocasa.stage_rubric_monitor
assert robots.robocasa.stage_rubric_config.StageRubricConfig.from_env({}).mode == "off"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_roborubric_client_encode_load_and_query(tmp_path: Path) -> None:
    png = _encode_rgb_png(np.zeros((16, 16, 3), dtype=np.uint8))
    assert png.startswith(b"\x89PNG\r\n\x1a\n")

    rubric_file = tmp_path / "rubrics.jsonl"
    rubric_file.write_text(
        json.dumps(
            {
                "case_id": "case01",
                "task": "ScrubCuttingBoard",
                "instruction": "Scrub the cutting board",
                "levels": [
                    {"level": 1, "description": "Untouched"},
                    {"level": 2, "description": "Done"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        load_rubric_entry(rubric_file, case_id="case01")["task"] == "ScrubCuttingBoard"
    )
    assert (
        load_rubric_entry(rubric_file, task_language="Scrub the cutting board")[
            "case_id"
        ]
        == "case01"
    )

    opener = _FakeOpener(
        {
            "model": "RoboRubric-4B",
            "usage": {"total_tokens": 128},
            "answers": {
                "progress": {"probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}},
            },
        }
    )
    status, parsed, err, elapsed = query_roborubric_score(
        opener,
        "http://127.0.0.1:18181/v1/systemone",
        10.0,
        "Scrub the cutting board",
        [png, png],
        {
            "type": "score",
            "instructions": "Rate",
            "criteria": {"1": "a", "2": "b", "3": "c"},
        },
        has_wrist=True,
    )
    assert status == "ok" and err is None and elapsed >= 0.0
    assert parsed is not None
    assert parsed["k_levels"] == 3
    assert parsed["pred_grade"] == 3
    assert abs(parsed["p_k"] - 0.7) < 1e-6
    assert abs(parsed["expected"] - (0.0 * 0.1 + 0.5 * 0.2 + 1.0 * 0.7)) < 1e-6
    sent = json.loads(opener.last_request.data.decode("utf-8"))
    assert "wrist camera view" in sent["state"]


def test_normalize_and_build_stage_question() -> None:
    opts = normalize_stage_rubric(
        ["1 - Drawer closed", "L2: Drawer open", "3. Straw grasped", "  "]
    )
    assert opts == ["Drawer closed", "Drawer open", "Straw grasped"]

    src, goal, q, disp = build_stage_question(
        mode="dynamic",
        task_language="Full task",
        stage_goal="Open drawer and grasp straw",
        stage_rubric=opts,
    )
    assert src == "astra_dynamic"
    assert goal == "Open drawer and grasp straw"
    assert q["type"] == "score"
    assert q["criteria"] == {
        "1": "1 - Drawer closed",
        "2": "2 - Drawer open",
        "3": "3 - Straw grasped",
    }
    assert len(disp) == 3

    src_g, goal_g, q_g, disp_g = build_stage_question(
        mode="rgen",
        task_language="Full task",
        stage_goal="Ignored",
        stage_rubric=opts,
    )
    assert src_g == "rgen"
    assert goal_g == "Full task"
    assert len(q_g["criteria"]) == 5
    assert len(disp_g) == 5


def test_stage_monitor_checkpoints_and_sliding_window(tmp_path: Path) -> None:
    prim = _FakePrimitives()
    mon = StageRubricMonitor(
        endpoint="http://127.0.0.1:18181/v1/systemone",
        output_dir=tmp_path,
        mode="dynamic",
        checkpoints=parse_checkpoints("15,28"),
        window_size=2,
        frame_layout="7plus1",
    )

    fake_scores = iter(
        [
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 3,
                    "probs": [0.7, 0.2, 0.1],
                    "p_k": 0.1,
                    "p_pen": 0.2,
                    "expected": 0.2,
                    "pred_grade": 1,
                },
                None,
                0.5,
            ),
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 3,
                    "probs": [0.1, 0.7, 0.2],
                    "p_k": 0.2,
                    "p_pen": 0.7,
                    "expected": 0.55,
                    "pred_grade": 2,
                },
                None,
                0.5,
            ),
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 3,
                    "probs": [0.05, 0.25, 0.7],
                    "p_k": 0.7,
                    "p_pen": 0.25,
                    "expected": 0.825,
                    "pred_grade": 3,
                },
                None,
                0.5,
            ),
        ]
    )

    with patch(
        "robots.robocasa.stage_rubric_monitor.query_roborubric_score",
        side_effect=lambda *a, **kw: next(fake_scores),
    ):
        box = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Full task",
            call_frame_start=0,
            stage_goal="Turn on faucet",
            stage_rubric=["Far", "Touching handle", "Water on"],
        )
        cb = box["on_chunk_end"]
        for c in range(1, 41):
            cb(c, 40, "cap")
        mon.finish_call(box, {"chunks": 40, "status": "cap"})

    win = mon.consume_window_for_step(step_idx=3)
    assert win is not None
    assert win["mode"] == "dynamic"
    assert win["frame_prefix"] == "current_rldx_call_chunk_0_to_c"
    assert len(win["recent_rldx_calls"]) == 1
    c0 = win["recent_rldx_calls"][0]
    assert c0["step"] == 3
    assert [t["c"] for t in c0["trace"]] == [15, 28, 40]
    assert c0["final_probs"] == [0.05, 0.25, 0.7]

    events = [
        json.loads(line)
        for line in (tmp_path / "decision/stage_rubric_events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(events) == 3
    assert [e["chunk"] for e in events] == [15, 28, 40]
    assert all(e["rubric_source"] == "astra_dynamic" and e["has_wrist"] for e in events)


def test_dynamic_rldx_tools_schema_and_prompts() -> None:
    prim = _FakePrimitives()
    t_skill, t_arm = make_dynamic_rldx_tools(prim)
    assert t_skill.name == "rldx_skill"
    assert t_arm.name == "rldx_arm"
    props = t_skill.input_schema["properties"]
    assert "stage_goal" in props and "stage_rubric" in props
    assert "stage_goal" in t_skill.input_schema["required"]
    assert "stage_rubric" in t_skill.input_schema["required"]

    res = t_skill(
        prompt="Full task",
        stage_goal="Open drawer",
        stage_rubric=["Closed", "Opening", "Open"],
    )
    assert res.data["ok"] is True
    assert prim.calls[0]["stage_goal"] == "Open drawer"

    env_patch = {
        STAGE_RUBRIC_ENDPOINT_ENV: "http://127.0.0.1:18181/v1/systemone",
        STAGE_RUBRIC_ANCHOR_FILE_ENV: "",
        STAGE_RUBRIC_ANOMALY_STOP_ENV: "0",
        STAGE_RUBRIC_COMPACT_ENV: "0",
    }
    with patch.dict(os.environ, {**env_patch, STAGE_RUBRIC_MODE_ENV: "off"}):
        p0 = system_prompt()
        assert "StageProgressMonitor" not in p0 and "StageRubricMonitor" not in p0
        assert stage_rubric_prompt_section() is None
    with patch.dict(os.environ, {**env_patch, STAGE_RUBRIC_MODE_ENV: "rgen"}):
        p1 = system_prompt()
        assert "StageProgressMonitor" in p1 and "StageRubricMonitor" not in p1
        rendered_rgen = format_prompt(p1["StageProgressMonitor"])
        assert "generic 1-5 progress rubric" in rendered_rgen
    with patch.dict(os.environ, {**env_patch, STAGE_RUBRIC_MODE_ENV: "dynamic"}):
        p2 = system_prompt()
        assert "StageRubricMonitor" in p2 and "StageProgressMonitor" not in p2
        rendered_legacy = format_prompt(p2["StageRubricMonitor"])
        assert "`stage_goal`" in rendered_legacy and "`stage_rubric`" in rendered_legacy


def test_v21_sticky_anchor_english_compact_and_calibration(tmp_path: Path) -> None:
    anchor_file = tmp_path / "anchors.jsonl"
    anchor_file.write_text(
        json.dumps(
            {
                "case_id": "case01",
                "task": "MakeToast",
                "instruction": "Put bread in toaster and press lever",
                "levels": [
                    {"level": 1, "description": "Bread untouched on counter"},
                    {"level": 2, "description": "Bread grasped by gripper"},
                    {"level": 3, "description": "Bread placed inside toaster slot"},
                    {"level": 4, "description": "Toaster lever pressed down"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert len(load_anchor_levels(anchor_file, case_id="case01")) == 4

    prim = _FakePrimitives()
    prim.task_progress = lambda: {"bread_in_toaster": False, "lever_down": False}
    mon = StageRubricMonitor(
        endpoint="http://127.0.0.1:18181/v1/systemone",
        output_dir=tmp_path,
        mode="dynamic",
        checkpoints=(15, 28),
        window_size=4,
        frame_layout="7plus1",
        anchor_file=anchor_file,
        case_id="case01",
        anomaly_stop=True,
        compact=True,
    )

    def _fake_score(_op, _ep, _to, _goal, _pngs, q_spec, has_wrist=False):
        k = len(q_spec["criteria"])
        return (
            "ok",
            {
                "model": "RR4B",
                "k_levels": k,
                "probs": [0.0] * (k - 1) + [1.0],
                "p_k": 1.0,
                "p_pen": 0.0,
                "expected": 0.95,
                "pred_grade": k,
            },
            None,
            0.2,
        )

    with patch(
        "robots.robocasa.stage_rubric_monitor.query_roborubric_score",
        side_effect=_fake_score,
    ):
        # Call 1: omit rubric -> demo1_anchor
        b1 = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Put bread in toaster and press lever",
            call_frame_start=0,
            start_task_progress={"bread_in_toaster": False, "lever_down": False},
        )
        assert b1["rubric_source"] == "demo1_anchor"
        assert b1["on_chunk_end"](15, 40, "cap", False, False) is None
        assert (
            b1["on_chunk_end"](28, 40, "cap", False, False) is None
        )  # NEVER stops on high E
        assert b1["on_chunk_end"](40, 40, "cap", False, False) is None
        mon.finish_call(b1, {"chunks": 40, "status": "cap"})
        w1 = mon.consume_window_for_step(
            1,
            task_progress={"bread_in_toaster": False, "lever_down": False},
            env_success=False,
        )
        assert w1 is not None
        assert "active_rubric" in w1 and len(w1["active_rubric"]) == 4
        assert "rubric" not in w1["recent_rldx_calls"][0]
        assert "calibration_note" in w1

        # Call 2: omit rubric -> demo1_anchor_sticky
        b2 = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Put bread in toaster and press lever",
            call_frame_start=10,
            start_task_progress={"bread_in_toaster": False, "lever_down": False},
        )
        assert b2["rubric_source"] == "demo1_anchor_sticky"

        # Call 3: non-ASCII drift rejected -> stays sticky
        b3 = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Put bread in toaster and press lever",
            call_frame_start=20,
            stage_goal="把面包放进烤面包机",
            stage_rubric=["未抓起面包", "已抓起面包", "面包放进槽内"],
            start_task_progress={"bread_in_toaster": False, "lever_down": False},
        )
        assert b3["rubric_source"] == "demo1_anchor_sticky"
        assert all(ord(ch) < 128 for lvl in b3["rubric"] for ch in lvl)

        # Call 4: Valid English macro update -> astra_dynamic, Call 5 -> astra_dynamic_sticky
        b4 = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Put bread in toaster and press lever",
            call_frame_start=30,
            stage_goal="Press toaster lever down",
            stage_rubric=[
                "Hand away from lever",
                "Hand touching lever",
                "Lever pressed down",
            ],
            start_task_progress={"bread_in_toaster": True, "lever_down": False},
        )
        assert b4["rubric_source"] == "astra_dynamic"
        b5 = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Put bread in toaster and press lever",
            call_frame_start=40,
            start_task_progress={"bread_in_toaster": True, "lever_down": False},
        )
        assert b5["rubric_source"] == "astra_dynamic_sticky"

        # Verify calibration_note suppressed when task_progress improved
        b5["on_chunk_end"](40, 40, "cap", False, False)
        mon.finish_call(b5, {"chunks": 40, "status": "cap"})
        w5 = mon.consume_window_for_step(
            5,
            task_progress={"bread_in_toaster": True, "lever_down": True},
            env_success=False,
        )
        assert w5 is not None and "calibration_note" not in w5


def test_v21_unilateral_anomaly_interrupts(tmp_path: Path) -> None:
    prim = _FakePrimitives()
    prim.task_progress = lambda: {"a": False, "b": False}
    mon = StageRubricMonitor(
        endpoint="http://127.0.0.1:18181/v1/systemone",
        output_dir=tmp_path,
        mode="rgen",
        checkpoints=(15, 28),
        anomaly_stop=True,
        compact=True,
    )

    # Case A: severe regression 0.78 -> 0.25 at c=28 triggers anomaly_regression
    seq_reg = iter(
        [
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 5,
                    "probs": [0, 0, 0, 0.9, 0.1],
                    "p_k": 0.1,
                    "p_pen": 0.9,
                    "expected": 0.78,
                    "pred_grade": 4,
                },
                None,
                0.2,
            ),
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 5,
                    "probs": [0.5, 0.5, 0, 0, 0],
                    "p_k": 0.0,
                    "p_pen": 0.0,
                    "expected": 0.25,
                    "pred_grade": 2,
                },
                None,
                0.2,
            ),
        ]
    )
    with patch(
        "robots.robocasa.stage_rubric_monitor.query_roborubric_score",
        side_effect=lambda *a, **kw: next(seq_reg),
    ):
        box = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Task",
            call_frame_start=0,
            start_task_progress={"a": False, "b": False},
        )
        assert box["on_chunk_end"](15, 40, "cap", False, False) is None
        assert box["on_chunk_end"](28, 40, "cap", False, False) == "anomaly_regression"
        mon.finish_call(box, {"chunks": 28, "status": "anomaly_regression"})
        win = mon.consume_window_for_step(
            2, task_progress={"a": False, "b": False}, env_success=False
        )
        assert win is not None and "interrupt_note" in win

    # Case B: grasp drop + drop >= 0.12 at c=28 triggers anomaly_grasp_drop
    seq_drop = iter(
        [
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 5,
                    "probs": [0, 0, 0.8, 0.2, 0],
                    "p_k": 0.0,
                    "p_pen": 0.2,
                    "expected": 0.52,
                    "pred_grade": 3,
                },
                None,
                0.2,
            ),
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 5,
                    "probs": [0.6, 0.4, 0, 0, 0],
                    "p_k": 0.0,
                    "p_pen": 0.0,
                    "expected": 0.20,
                    "pred_grade": 1,
                },
                None,
                0.2,
            ),
        ]
    )
    with patch(
        "robots.robocasa.stage_rubric_monitor.query_roborubric_score",
        side_effect=lambda *a, **kw: next(seq_drop),
    ):
        box2 = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Task",
            call_frame_start=0,
            start_task_progress={"a": False, "b": False},
        )
        assert box2["on_chunk_end"](15, 40, "cap", True, True) is None
        assert box2["on_chunk_end"](28, 40, "cap", True, False) == "anomaly_grasp_drop"

    # Case C: protected if task_progress improved
    prim.task_progress = lambda: {"a": True, "b": False}
    seq_prot = iter(
        [
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 5,
                    "probs": [0, 0, 0, 0.9, 0.1],
                    "p_k": 0.1,
                    "p_pen": 0.9,
                    "expected": 0.80,
                    "pred_grade": 4,
                },
                None,
                0.2,
            ),
            (
                "ok",
                {
                    "model": "RR4B",
                    "k_levels": 5,
                    "probs": [0.8, 0.2, 0, 0, 0],
                    "p_k": 0.0,
                    "p_pen": 0.0,
                    "expected": 0.10,
                    "pred_grade": 1,
                },
                None,
                0.2,
            ),
        ]
    )
    with patch(
        "robots.robocasa.stage_rubric_monitor.query_roborubric_score",
        side_effect=lambda *a, **kw: next(seq_prot),
    ):
        box3 = mon.start_call(
            primitives=prim,
            action_name="rldx_skill",
            task_language="Task",
            call_frame_start=0,
            start_task_progress={"a": False, "b": False},
        )
        assert box3["on_chunk_end"](15, 40, "cap", True, True) is None
        assert box3["on_chunk_end"](28, 40, "cap", True, False) is None


def test_v21_sticky_tool_schema_and_anchor_prompt(tmp_path: Path) -> None:
    anchor_file = tmp_path / "anchors.jsonl"
    anchor_file.write_text(
        json.dumps(
            {
                "case_id": "case07",
                "task": "DemoTask",
                "instruction": "Demo",
                "levels": [
                    {"level": 1, "description": "Initial untouched state"},
                    {"level": 2, "description": "Object grasped"},
                    {"level": 3, "description": "Object placed in target"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    prim = _FakePrimitives()
    t_skill, _ = make_dynamic_rldx_tools(prim, sticky_optional=True)
    req = t_skill.input_schema.get("required", [])
    assert "prompt" in req
    assert "stage_goal" not in req and "stage_rubric" not in req
    assert t_skill(prompt="Full task").data["ok"] is True
    assert t_skill(prompt="Full task", stage_rubric=[]).data["ok"] is True

    env_patch = {
        STAGE_RUBRIC_ENDPOINT_ENV: "http://127.0.0.1:18181/v1/systemone",
        STAGE_RUBRIC_MODE_ENV: "dynamic",
        STAGE_RUBRIC_ANCHOR_FILE_ENV: str(anchor_file),
        STAGE_RUBRIC_ANOMALY_STOP_ENV: "1",
        STAGE_RUBRIC_COMPACT_ENV: "1",
        CASE_ID_ENV: "case07",
    }
    with patch.dict(os.environ, env_patch):
        prompt_tree = system_prompt()
        rendered = format_prompt(
            prompt_tree,
            variables={
                "task_name": "DemoTask",
                "memory_dir": str(tmp_path / "memory"),
            },
        )
        assert "StageRubricMonitor" in rendered
        assert "Preloaded Default 1-Demo Macro Rubric" in rendered
        assert "Object placed in target" in rendered
        assert "OPTIONAL and STICKY" in rendered
        assert "Unilateral Anomaly Brake" in rendered
        assert "Truth-Calibrated Window" in rendered
        assert "{{" not in rendered


def test_toolkit_wires_stage_rubric_monitor_only_in_evaluation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_single_arm_primitives: type,
) -> None:
    import robots.robocasa.primitives as primitives_module

    base_fake_cls = fake_single_arm_primitives.for_robot(
        primitives_module.RoboCasaPrimitives
    )

    class _FakeWithMonitor(base_fake_cls):
        def set_stage_rubric_monitor(self, monitor) -> None:
            self.attached_monitor = monitor

    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )
    monkeypatch.setattr(primitives_module, "RoboCasaPrimitives", _FakeWithMonitor)
    monkeypatch.setattr(robocasa_toolkit, "get_output_dir", lambda: tmp_path)
    monkeypatch.setattr(
        robocasa_toolkit.robocasa_tools,
        "dump_state",
        lambda primitives, state, log: SimpleNamespace(
            step_idx=0, terminated=False, extras={}
        ),
    )

    env_patch = {
        STAGE_RUBRIC_MODE_ENV: "dynamic",
        STAGE_RUBRIC_ENDPOINT_ENV: "http://127.0.0.1:18181/v1/systemone",
        STAGE_RUBRIC_COMPACT_ENV: "1",
        STAGE_RUBRIC_ANOMALY_STOP_ENV: "1",
    }
    with patch.dict(os.environ, env_patch):
        eval_tk = robocasa_toolkit.RoboCasaToolkit(
            runtime_kwargs={"env_client": object(), "vla_client": object()},
            dashboard_events=NullDashboardEventSink(),
            memory=MemoryManager(tmp_path / "memory"),
            mode="evaluation",
        )
        assert eval_tk._stage_rubric_monitor is not None
        assert eval_tk._primitives.attached_monitor is eval_tk._stage_rubric_monitor
        rldx_skill = {t.name: t for t in eval_tk.list_tools()}["rldx_skill"]
        assert "stage_goal" in rldx_skill.input_schema["properties"]
        assert "stage_goal" not in rldx_skill.input_schema.get("required", [])

        explore_tk = robocasa_toolkit.RoboCasaToolkit(
            runtime_kwargs={"env_client": object(), "vla_client": object()},
            dashboard_events=NullDashboardEventSink(),
            memory=MemoryManager(tmp_path / "memory"),
            mode="exploration",
        )
        assert explore_tk._stage_rubric_monitor is None
        explore_rldx = {t.name: t for t in explore_tk.list_tools()}["rldx_skill"]
        assert "stage_goal" not in explore_rldx.input_schema["properties"]


def test_eval_runner_dry_run_and_audit_helpers(tmp_path: Path) -> None:
    cases = load_composite_seen_cases()
    assert len(cases) == 80
    assert (
        cases["case01"]["task"] == "ScrubCuttingBoard" and cases["case01"]["seed"] == 1
    )

    out_dir = tmp_path / "dry-arm2"
    rc = eval_main(
        [
            "--arm",
            "arm2",
            "--cases",
            "case01,case21",
            "--vla-endpoints",
            "http://127.0.0.1:18941",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["stage_rubric_mode"] == "dynamic"
    assert manifest["config"]["compact"] is True
    assert manifest["config"]["anomaly_stop"] is True
    assert Path(manifest["config"]["anchor_file"]).is_file()

    # Exact McNemar p-value sanity check
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    assert abs(exact_mcnemar_pvalue(0, 6) - (2.0 / 64.0)) < 1e-9

    # Audit loader + zero-action glitch filtering
    arm_dir = tmp_path / "arm_sample"
    ep_ok = arm_dir / "case01" / "attempt_01"
    ep_ok.mkdir(parents=True)
    (ep_ok / "result.json").write_text(
        json.dumps(
            {
                "valid": True,
                "success": True,
                "task_name": "ScrubCuttingBoard",
                "elapsed_s": 120.5,
            }
        ),
        encoding="utf-8",
    )
    (ep_ok / "states.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"extras": {"task_progress": {"done": False}}},
                    {
                        "command": {"action": "rldx_skill"},
                        "extras": {"task_progress": {"done": True}},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    ep_glitch = arm_dir / "case02" / "attempt_01"
    ep_glitch.mkdir(parents=True)
    (ep_glitch / "result.json").write_text(
        json.dumps(
            {
                "valid": True,
                "success": False,
                "task_name": "ScrubCuttingBoard",
                "elapsed_s": 5.0,
            }
        ),
        encoding="utf-8",
    )
    (ep_glitch / "states.json").write_text(
        json.dumps({"steps": [{"extras": {}}]}), encoding="utf-8"
    )

    loaded = load_arm(str(arm_dir))
    assert list(loaded.keys()) == ["case01"]
    stats = compute_arm_stats(loaded)
    assert stats["valid"] == 1 and stats["success"] == 1 and stats["tasks_solved"] == 1


def test_rldx_skill_on_chunk_end_anomaly_and_success_priority() -> None:
    from robots.robocasa.rldx_skill import RLDXSkill

    class _MockEnv:
        def __init__(self, succeed_at_chunk: int | None = None) -> None:
            self.steps = 0
            self.succeed_at_chunk = succeed_at_chunk
            self.current_raw_obs = {"robot0_base_pos": np.zeros(3)}
            self.eef_pos = np.array([0.0, 0.0, 1.0])
            self.gripper_qpos = np.array([0.04, -0.04])

        def step(self, action) -> None:
            self.steps += 1
            self.eef_pos = self.eef_pos + np.array([0.02, 0.0, 0.0])

        def check_success(self) -> bool:
            if self.succeed_at_chunk is None:
                return False
            return (self.steps // 2) >= self.succeed_at_chunk

        def render_camera(self, *_a, **_kw):
            return np.zeros((32, 32, 3), dtype=np.uint8)

    class _MockVLA:
        def predict(self, _obs, _opts):
            return {
                "action.end_effector_position": np.zeros((1, 2, 3), dtype=np.float32),
                "action.end_effector_rotation": np.zeros((1, 2, 3), dtype=np.float32),
                "action.gripper_close": np.zeros((1, 2, 1), dtype=np.float32),
                "action.base_motion": np.zeros((1, 2, 4), dtype=np.float32),
                "action.control_mode": np.zeros((1, 2, 1), dtype=np.float32),
            }

    # 1. Anomaly callback halts loop early at chunk 2
    env1 = _MockEnv(succeed_at_chunk=None)
    skill1 = RLDXSkill(env1, vla_client=_MockVLA())
    skill1._load = lambda: None
    skill1._seed_hist = lambda _p: None
    skill1._hist = [object()]
    skill1._build_obs = lambda _p: {}
    skill1._build_env_action = lambda *_a: np.zeros(12)
    skill1._record_frame = lambda _p: None
    skill1._grasp_contact = lambda: (False, None)
    seen1: list[tuple[int, str]] = []

    def _cb_interrupt(chunk_idx, max_chunks, status, grasp_ever, grasped_now):
        seen1.append((chunk_idx, status))
        return "anomaly_regression" if chunk_idx == 2 else None

    res1 = skill1.run(
        "Full task",
        max_chunks=5,
        n_action_steps=2,
        settle_patience=999,
        on_chunk_end=_cb_interrupt,
    )
    assert res1["status"] == "anomaly_regression"
    assert res1["chunks"] == 2
    assert seen1 == [(1, "cap"), (2, "cap")]

    # 2. stop_on_success takes priority and notifies callback with status="success"
    env2 = _MockEnv(succeed_at_chunk=2)
    skill2 = RLDXSkill(env2, vla_client=_MockVLA())
    skill2._load = lambda: None
    skill2._seed_hist = lambda _p: None
    skill2._hist = [object()]
    skill2._build_obs = lambda _p: {}
    skill2._build_env_action = lambda *_a: np.zeros(12)
    skill2._record_frame = lambda _p: None
    skill2._grasp_contact = lambda: (True, "obj")
    seen2: list[tuple[int, str]] = []

    res2 = skill2.run(
        "Full task",
        max_chunks=5,
        n_action_steps=2,
        settle_patience=999,
        on_chunk_end=lambda c, m, st, ge, gn: (
            seen2.append((c, st)) or ("anomaly_regression" if c == 2 else None)
        ),
    )
    assert res2["status"] == "success"
    assert res2["chunks"] == 2
    assert seen2 == [(1, "cap"), (2, "success")]
