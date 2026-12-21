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

"""Lightweight HTTP client and rubric JSONL utilities for RoboRubric scoring."""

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

from rpent.utils.logging import get_logger

logger = get_logger("roborubric_client")

CASE_ID_ENV = "RPENT_CASE_ID"
DEFAULT_TIMEOUT_S = 25.0


def _encode_rgb_png(frame: Any) -> bytes:
    """Encode an HxWx3 RGB uint8 image array into PNG bytes.

    Args:
        frame: Array-like RGB image with shape ``(H, W, 3)``.

    Returns:
        Raw PNG-encoded image bytes.
    """
    import numpy as np
    from PIL import Image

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
    """Load the rubric row matching ``case_id`` (preferred) or task instruction.

    Args:
        rubric_file: Path to a JSONL file containing rubric rows.
        case_id: Optional case identifier (e.g. ``"case01"``) matched first.
        task_language: Optional exact task instruction or task name fallback.

    Returns:
        The matched rubric dictionary.

    Raises:
        KeyError: If no row matches ``case_id`` or ``task_language``.
    """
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
            if (
                row.get("instruction") == task_language
                or row.get("task") == task_language
            ):
                return row
    raise KeyError(
        f"No rubric entry found in {rubric_file} for "
        f"case_id={case_id!r}, task={task_language!r}"
    )


def load_anchor_levels(
    anchor_file: Path | None,
    *,
    case_id: str | None = None,
    task_language: str | None = None,
) -> list[str]:
    """Load ordered macro rubric descriptions from a 1-demo anchor JSONL file.

    Args:
        anchor_file: Optional path to the anchor JSONL file.
        case_id: Optional case identifier used for lookup.
        task_language: Optional task instruction or task name fallback.

    Returns:
        Ordered list of normalized level descriptions, or an empty list when
        no valid multi-level anchor is available.
    """
    if anchor_file is None or not anchor_file.is_file():
        return []
    try:
        entry = load_rubric_entry(
            anchor_file, case_id=case_id, task_language=task_language
        )
    except KeyError:
        return []
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Failed to read anchor rubric from %s: %s", anchor_file, exc)
        return []

    levels = entry.get("levels") or []
    try:
        ordered = sorted(levels, key=lambda item: int(item.get("level", 0)))
    except (TypeError, ValueError) as exc:
        logger.warning("Malformed anchor levels in %s: %s", anchor_file, exc)
        return []

    descriptions = [
        " ".join(str(item.get("description", "")).strip().split())
        for item in ordered
        if isinstance(item, dict) and str(item.get("description", "")).strip()
    ]
    return descriptions if len(descriptions) >= 2 else []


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
    """Query a RoboRubric ``/v1/systemone`` endpoint and parse the score readout.

    Args:
        opener: ``urllib.request.OpenerDirector``-compatible HTTP opener.
        endpoint: Full ``/v1/systemone`` endpoint URL.
        timeout_s: HTTP request timeout in seconds.
        task_language: Task or stage goal text passed in ``state``.
        pngs: Ordered list of PNG-encoded frames.
        question_spec: Score question specification (``type``, ``instructions``,
            ``criteria``).
        has_wrist: Whether the final image in ``pngs`` is the wrist close-up.

    Returns:
        Tuple ``(status, parsed, error, elapsed_s)`` where ``status`` is
        ``"ok"`` or ``"unavailable"``.
    """
    images = [
        "data:image/png;base64," + base64.b64encode(png).decode("ascii") for png in pngs
    ]
    state_text = f"Task: {task_language}"
    if has_wrist and len(pngs) >= 2:
        state_text += (
            f"\nVisual layout: Images 1-{len(pngs) - 1} are third-person "
            f"agentview frames; Image {len(pngs)} is the final close-up wrist "
            "camera view."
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
        answer = result["answers"]["progress"]
        raw_probs = answer["probabilities"]
        k_levels = len(raw_probs)
        if k_levels == 0:
            raise ValueError("Empty probabilities returned")
        probs = [float(raw_probs[str(i)]) for i in range(k_levels)]
        if not all(math.isfinite(p) for p in probs):
            raise ValueError("Non-finite probabilities returned")
        p_k = probs[-1]
        p_pen = probs[-2] if k_levels >= 2 else 0.0
        expected = sum((i / max(1, k_levels - 1)) * p for i, p in enumerate(probs))
        pred_grade = max(range(k_levels), key=probs.__getitem__) + 1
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
