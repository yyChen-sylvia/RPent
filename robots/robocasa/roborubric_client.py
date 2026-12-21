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

"""Lightweight HTTP client and rubric utilities for RoboRubric scoring."""

from __future__ import annotations

import base64
import io
import json
import math
from http.client import HTTPException
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.error import URLError
from urllib.request import Request

import numpy as np
from PIL import Image

CASE_ID_ENV = "RPENT_CASE_ID"
DEFAULT_TIMEOUT_S = 25.0

CUSTOM_INSTRUCTIONS = (
    "Given the task, assign a discrete progress score reward "
    "for the robot in the video."
)

ROBOREWARD_DEFAULT_INSTRUCTIONS = (
    "Given the task, assign a discrete progress score reward (1,2,3,4,5) "
    "for the robot in the video.\n"
    "Rubric for end-of-episode progress "
    "(judge only the final state without time limits):"
)

ROBOREWARD_DEFAULT_CRITERIA: dict[str, str] = {
    "1": "1 - No Success: Final state shows no goal-relevant change for the command.",
    "2": "2 - Minimal Progress: Final state shows a small but insufficient change toward the goal.",
    "3": (
        "3 - Partial Completion: The final state shows good progress toward the goal "
        "but violates more than one requirement or a major requirement."
    ),
    "4": (
        "4 - Near Completion: Final state is correct in region and intent "
        "but misses a single minor requirement."
    ),
    "5": "5 - Perfect Completion: Final state satisfies all requirements.",
}


def _encode_rgb_png(frame: np.ndarray) -> bytes:
    """Encode an HxWx3 RGB uint8 numpy array to PNG bytes."""
    arr = np.asarray(frame, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def load_rubric_entry(
    rubric_file: Path,
    *,
    case_id: str | None = None,
    task_language: str | None = None,
) -> dict[str, Any]:
    """Load the rubric row matching ``case_id`` (preferred) or exact task instruction."""
    rows = [
        json.loads(line)
        for line in rubric_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if case_id:
        for row in rows:
            if row.get("case_id") == case_id:
                return row
    if task_language:
        for row in rows:
            if row.get("instruction") == task_language or row.get("task") == task_language:
                return row
    raise KeyError(
        f"No rubric entry found in {rubric_file} for case_id={case_id!r}, task={task_language!r}"
    )


def query_roborubric_score(
    opener: Any,
    endpoint: str,
    timeout_s: float,
    task_language: str,
    pngs: list[bytes],
    question_spec: dict[str, Any],
    *,
    has_wrist: bool = False,
) -> tuple[str, dict[str, Any] | None, str | None, float]:
    """Query a RoboRubric ``/v1/systemone`` score endpoint and parse probability readout."""
    images = [
        "data:image/png;base64," + base64.b64encode(p).decode("ascii")
        for p in pngs
    ]
    state_text = f"Task: {task_language}"
    if has_wrist and len(pngs) >= 2:
        state_text += (
            f"\nVisual layout: Images 1-{len(pngs) - 1} are third-person agentview frames; "
            f"Image {len(pngs)} is the final close-up wrist camera view."
        )
    payload = {
        "state": state_text,
        "images": images,
        "questions": {"progress": question_spec},
    }
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = perf_counter()
    try:
        with opener.open(request, timeout=timeout_s) as response:
            result = json.load(response)
        ans = result["answers"]["progress"]
        raw_probs = ans["probabilities"]
        k_levels = len(raw_probs)
        probs = [float(raw_probs[str(i)]) for i in range(k_levels)]
        if not all(math.isfinite(p) for p in probs):
            raise ValueError("Non-finite probabilities returned")
        p_k = probs[-1]
        p_pen = probs[-2] if k_levels >= 2 else 0.0
        expected = sum((i / max(1, k_levels - 1)) * p for i, p in enumerate(probs))
        pred_grade = int(np.argmax(probs)) + 1
        parsed = {
            "model": result.get("model"),
            "usage": result.get("usage"),
            "k_levels": k_levels,
            "probs": probs,
            "p_k": p_k,
            "p_pen": p_pen,
            "expected": expected,
            "pred_grade": pred_grade,
        }
        return "ok", parsed, None, perf_counter() - started
    except (OSError, HTTPException, URLError, KeyError, ValueError, TypeError) as exc:
        return "unavailable", None, str(exc), perf_counter() - started
