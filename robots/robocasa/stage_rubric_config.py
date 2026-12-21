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

"""Typed configuration and boundary validation for StageRubricMonitor."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from robots.robocasa.roborubric_client import CASE_ID_ENV, DEFAULT_TIMEOUT_S

STAGE_RUBRIC_MODE_ENV = "RPENT_STAGE_RUBRIC_MODE"
STAGE_RUBRIC_ENDPOINT_ENV = "RPENT_STAGE_RUBRIC_ENDPOINT"
STAGE_RUBRIC_TIMEOUT_ENV = "RPENT_STAGE_RUBRIC_TIMEOUT_S"
STAGE_RUBRIC_CHECKPOINTS_ENV = "RPENT_STAGE_RUBRIC_CHECKPOINTS"
STAGE_RUBRIC_WINDOW_SIZE_ENV = "RPENT_STAGE_RUBRIC_WINDOW_SIZE"
STAGE_RUBRIC_FRAME_LAYOUT_ENV = "RPENT_STAGE_RUBRIC_FRAME_LAYOUT"
STAGE_RUBRIC_ANCHOR_FILE_ENV = "RPENT_STAGE_RUBRIC_ANCHOR_FILE"
STAGE_RUBRIC_ANOMALY_STOP_ENV = "RPENT_STAGE_RUBRIC_ANOMALY_STOP"
STAGE_RUBRIC_COMPACT_ENV = "RPENT_STAGE_RUBRIC_COMPACT"

VALID_STAGE_RUBRIC_MODES = ("off", "rgen", "dynamic")
VALID_STAGE_FRAME_LAYOUTS = ("7plus1", "agentview8")

DEFAULT_STAGE_CHECKPOINTS = (15, 28)
DEFAULT_WINDOW_SIZE = 4
DEFAULT_STAGE_FRAME_LAYOUT = "7plus1"

_TRUE_STRINGS = frozenset({"1", "true", "yes"})
_FALSE_STRINGS = frozenset({"0", "false", "no"})


def parse_checkpoints(raw: str | None) -> tuple[int, ...]:
    """Parse a comma-separated list of positive chunk checkpoint indices.

    Args:
        raw: Comma-separated checkpoint string (e.g. ``"15,28"``) or ``None``.

    Returns:
        Sorted, deduplicated tuple of positive checkpoint indices. Defaults to
        :data:`DEFAULT_STAGE_CHECKPOINTS` when ``raw`` is ``None`` or blank.

    Raises:
        ValueError: If any token is not a positive integer.
    """
    if raw is None or not raw.strip():
        return DEFAULT_STAGE_CHECKPOINTS
    values: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            val = int(token)
        except ValueError as exc:
            raise ValueError(
                f"{STAGE_RUBRIC_CHECKPOINTS_ENV} entries must be integers, "
                f"got {token!r}"
            ) from exc
        if val < 1:
            raise ValueError(
                f"{STAGE_RUBRIC_CHECKPOINTS_ENV} entries must be >= 1, got {val}"
            )
        values.add(val)
    if not values:
        raise ValueError(
            f"{STAGE_RUBRIC_CHECKPOINTS_ENV} must contain at least one positive integer"
        )
    return tuple(sorted(values))


def _parse_bool_env(
    env: Mapping[str, str], name: str, *, default: bool = False
) -> bool:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in _TRUE_STRINGS:
        return True
    if norm in _FALSE_STRINGS:
        return False
    raise ValueError(f"{name} must be a boolean ('0'/'1'), got {raw!r}")


def _parse_positive_float_env(
    env: Mapping[str, str], name: str, *, default: float
) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return val


def _parse_positive_int_env(env: Mapping[str, str], name: str, *, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {val}")
    return val


@dataclass(frozen=True)
class StageRubricConfig:
    """Validated runtime configuration for :class:`StageRubricMonitor`.

    Attributes:
        mode: Monitoring mode (``"off"``, ``"rgen"``, or ``"dynamic"``).
        endpoint: RoboRubric ``/v1/systemone`` endpoint URL.
        timeout_s: Per-request HTTP timeout in seconds.
        checkpoints: Sorted positive chunk indices queried mid-call.
        window_size: Maximum number of recent VLA calls retained in the window.
        frame_layout: Frame sampling layout (``"7plus1"`` or ``"agentview8"``).
        anchor_file: Optional path to a 1-demo anchor rubric JSONL file.
        case_id: Optional case identifier for anchor lookup.
        anomaly_stop: Enable unilateral mid-call anomaly early-stop.
        compact: Enable compact deduped window and truth-grounded calibration.
    """

    mode: str = "off"
    endpoint: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    checkpoints: tuple[int, ...] = DEFAULT_STAGE_CHECKPOINTS
    window_size: int = DEFAULT_WINDOW_SIZE
    frame_layout: str = DEFAULT_STAGE_FRAME_LAYOUT
    anchor_file: Path | None = None
    case_id: str | None = None
    anomaly_stop: bool = False
    compact: bool = False

    def __post_init__(self) -> None:
        """Normalize and validate all configuration fields at construction."""
        mode_norm = (self.mode or "off").strip().lower()
        if mode_norm not in VALID_STAGE_RUBRIC_MODES:
            raise ValueError(
                f"Unsupported StageRubricMonitor mode {self.mode!r}; "
                f"expected one of {VALID_STAGE_RUBRIC_MODES}"
            )
        object.__setattr__(self, "mode", mode_norm)
        object.__setattr__(self, "endpoint", (self.endpoint or "").strip())

        timeout = float(self.timeout_s)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError(
                f"timeout_s must be finite and > 0, got {self.timeout_s!r}"
            )
        object.__setattr__(self, "timeout_s", timeout)

        cp_values = {int(c) for c in self.checkpoints}
        if not cp_values or any(c < 1 for c in cp_values):
            raise ValueError(
                f"checkpoints must contain positive integers, got {self.checkpoints!r}"
            )
        object.__setattr__(self, "checkpoints", tuple(sorted(cp_values)))

        window = int(self.window_size)
        if window < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size!r}")
        object.__setattr__(self, "window_size", window)

        layout = (self.frame_layout or DEFAULT_STAGE_FRAME_LAYOUT).strip()
        if layout not in VALID_STAGE_FRAME_LAYOUTS:
            raise ValueError(
                f"Unsupported frame_layout {self.frame_layout!r}; "
                f"expected one of {VALID_STAGE_FRAME_LAYOUTS}"
            )
        object.__setattr__(self, "frame_layout", layout)

        anchor = Path(self.anchor_file) if self.anchor_file else None
        object.__setattr__(self, "anchor_file", anchor)

        case = (self.case_id or "").strip() or None
        object.__setattr__(self, "case_id", case)

        object.__setattr__(self, "anomaly_stop", bool(self.anomaly_stop))
        object.__setattr__(self, "compact", bool(self.compact))

    @property
    def enabled(self) -> bool:
        """Return ``True`` when monitoring is active and an endpoint is configured."""
        return self.mode in ("rgen", "dynamic") and bool(self.endpoint)

    @property
    def sticky_optional(self) -> bool:
        """Return ``True`` when ``dynamic`` mode uses optional sticky rubrics."""
        return self.mode == "dynamic" and (self.compact or self.anchor_file is not None)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> StageRubricConfig:
        """Parse and validate a :class:`StageRubricConfig` from environment variables.

        Args:
            environ: Mapping to read from; defaults to :data:`os.environ`.

        Returns:
            Validated :class:`StageRubricConfig` instance.
        """
        env = os.environ if environ is None else environ
        mode = env.get(STAGE_RUBRIC_MODE_ENV, "off").strip().lower() or "off"
        endpoint = env.get(STAGE_RUBRIC_ENDPOINT_ENV, "").strip()
        timeout_s = _parse_positive_float_env(
            env, STAGE_RUBRIC_TIMEOUT_ENV, default=DEFAULT_TIMEOUT_S
        )
        checkpoints = parse_checkpoints(env.get(STAGE_RUBRIC_CHECKPOINTS_ENV))
        window_size = _parse_positive_int_env(
            env, STAGE_RUBRIC_WINDOW_SIZE_ENV, default=DEFAULT_WINDOW_SIZE
        )
        frame_layout = (
            env.get(STAGE_RUBRIC_FRAME_LAYOUT_ENV, DEFAULT_STAGE_FRAME_LAYOUT).strip()
            or DEFAULT_STAGE_FRAME_LAYOUT
        )
        anchor_raw = env.get(STAGE_RUBRIC_ANCHOR_FILE_ENV, "").strip()
        anchor_file = Path(anchor_raw) if anchor_raw else None
        case_id = env.get(CASE_ID_ENV, "").strip() or None
        anomaly_stop = _parse_bool_env(
            env, STAGE_RUBRIC_ANOMALY_STOP_ENV, default=False
        )
        compact = _parse_bool_env(env, STAGE_RUBRIC_COMPACT_ENV, default=False)
        return cls(
            mode=mode,
            endpoint=endpoint,
            timeout_s=timeout_s,
            checkpoints=checkpoints,
            window_size=window_size,
            frame_layout=frame_layout,
            anchor_file=anchor_file,
            case_id=case_id,
            anomaly_stop=anomaly_stop,
            compact=compact,
        )

    def to_env(self) -> dict[str, str]:
        """Serialize this configuration back into ``RPENT_STAGE_RUBRIC_*`` env vars.

        Returns:
            Dictionary of environment variable names to string values.
        """
        env = {
            STAGE_RUBRIC_MODE_ENV: self.mode,
            STAGE_RUBRIC_ENDPOINT_ENV: self.endpoint,
            STAGE_RUBRIC_TIMEOUT_ENV: str(self.timeout_s),
            STAGE_RUBRIC_CHECKPOINTS_ENV: ",".join(str(c) for c in self.checkpoints),
            STAGE_RUBRIC_WINDOW_SIZE_ENV: str(self.window_size),
            STAGE_RUBRIC_FRAME_LAYOUT_ENV: self.frame_layout,
            STAGE_RUBRIC_ANCHOR_FILE_ENV: (
                str(self.anchor_file) if self.anchor_file is not None else ""
            ),
            STAGE_RUBRIC_ANOMALY_STOP_ENV: "1" if self.anomaly_stop else "0",
            STAGE_RUBRIC_COMPACT_ENV: "1" if self.compact else "0",
        }
        if self.case_id is not None:
            env[CASE_ID_ENV] = self.case_id
        return env
