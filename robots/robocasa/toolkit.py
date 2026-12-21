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

"""RoboCasa toolkit: common tools + RoboCasa primitives.

Inherits the common file/IO tools from :class:`Toolkit` and registers the
RoboCasa primitives (``move_to``, ``rldx_skill``, ``release``, ...) on top.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.robocasa import tools as robocasa_tools
from robots.robocasa.roborubric_client import DEFAULT_TIMEOUT_S
from robots.robocasa.stage_rubric_monitor import (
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
    StageRubricMonitor,
    make_dynamic_rldx_tools,
    parse_checkpoints,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager

logger = get_logger("robocasa_toolkit")


class RoboCasaToolkit(Toolkit):
    """Toolkit for the RoboCasa robot."""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        enable_direct_action: bool = False,
        mode: str = "evaluation",
        attempts_per_session: int = 0,
        state_output_dir: Path | str | None = None,
    ) -> None:
        """Create a RoboCasa toolkit, wiring the primitives and tools."""
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported RoboCasa toolkit mode: {mode!r}")
        output_dir = Path(state_output_dir or get_output_dir())
        state = EnvState(output_dir)
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
        )
        self._mode = mode
        self._attempt = 1
        self._attempts_per_session = max(0, int(attempts_per_session))
        self._stage_rubric_monitor: StageRubricMonitor | None = None
        sr_mode = os.environ.get(STAGE_RUBRIC_MODE_ENV, "off").strip().lower()
        sr_endpoint = os.environ.get(STAGE_RUBRIC_ENDPOINT_ENV, "").strip()
        if mode == "evaluation" and sr_mode in ("rgen", "dynamic") and sr_endpoint:
            sr_timeout = float(
                os.environ.get(STAGE_RUBRIC_TIMEOUT_ENV, str(DEFAULT_TIMEOUT_S))
            )
            sr_checkpoints = parse_checkpoints(
                os.environ.get(STAGE_RUBRIC_CHECKPOINTS_ENV)
            )
            sr_window = int(
                os.environ.get(STAGE_RUBRIC_WINDOW_SIZE_ENV, str(DEFAULT_WINDOW_SIZE))
            )
            sr_layout = os.environ.get(
                STAGE_RUBRIC_FRAME_LAYOUT_ENV, DEFAULT_STAGE_FRAME_LAYOUT
            )
            sr_anchor_raw = os.environ.get(STAGE_RUBRIC_ANCHOR_FILE_ENV, "").strip()
            sr_anchor = Path(sr_anchor_raw) if sr_anchor_raw else None
            sr_anomaly = (
                os.environ.get(STAGE_RUBRIC_ANOMALY_STOP_ENV, "0").strip() == "1"
            )
            sr_compact = os.environ.get(STAGE_RUBRIC_COMPACT_ENV, "0").strip() == "1"
            self._stage_rubric_monitor = StageRubricMonitor(
                sr_endpoint,
                output_dir,
                mode=sr_mode,
                timeout_s=sr_timeout,
                checkpoints=sr_checkpoints,
                window_size=sr_window,
                frame_layout=sr_layout,
                anchor_file=sr_anchor,
                anomaly_stop=sr_anomaly,
                compact=sr_compact,
            )
        self.init_primitives(
            runtime_kwargs={
                **runtime_kwargs,
                "allow_reset": mode == "exploration",
            }
        )
        self._register_robocasa_tools()
        if enable_direct_action:
            self.add_tool(
                direct_action_tool(
                    self._primitives.env.action_specs, self._primitives.execute_action
                )
            )

    def _register_robocasa_tools(self) -> None:
        self.add_tools(iter_tools(self._primitives))
        for definition in iter_tools(robocasa_tools):
            handler = (
                definition
                if definition.name == "finish"
                else partial(definition, state=self._state)
            )
            self.add_tool(
                definition.with_handler(handler), replace=definition.name == "finish"
            )

        if self._mode == "exploration":
            self.add_tool(
                self._primitives.reset.with_handler(self._reset_episode), replace=True
            )
            self.add_tool(
                robocasa_tools.finish.with_handler(
                    partial(self._guarded_finish, robocasa_tools.finish)
                ),
                replace=True,
            )

        if (
            self._stage_rubric_monitor is not None
            and self._stage_rubric_monitor.mode == "dynamic"
        ):
            sticky_opt = bool(
                self._stage_rubric_monitor.compact
                or self._stage_rubric_monitor.anchor_file is not None
            )
            for dyn_tool in make_dynamic_rldx_tools(
                self._primitives, sticky_optional=sticky_opt
            ):
                self.add_tool(dyn_tool, replace=True)

    def _guarded_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        budget = self._attempts_per_session
        if budget and not self.solved() and self._attempt < budget:
            payload = {
                "error": "finish refused",
                "reason": (
                    f"This session has {budget - self._attempt} of its {budget} "
                    "attempts left. Archive the attempt, reset, and change the plan."
                ),
            }
            return ToolResult(data=payload)
        return inner(**kwargs)

    def _reset_episode(self) -> ToolResult:
        if self.solved():
            payload = {
                "error": "reset refused",
                "reason": "The task is already solved; save artifacts and finish.",
            }
            return ToolResult(data=payload)
        budget = self._attempts_per_session
        if budget and self._attempt >= budget:
            payload = {
                "error": "reset refused",
                "reason": (
                    f"This session's attempt budget is spent ({budget} attempts). "
                    "Update the handoff notes and finish this session."
                ),
            }
            return ToolResult(data=payload)
        result = self._primitives.reset().to_dict()
        if result.get("error"):
            payload = result
            return ToolResult(data=payload)
        self._attempt += 1
        payload = {
            **result,
            "attempt": self._attempt,
            "notice": "Fresh episode started. Re-run perception before acting.",
        }
        return ToolResult(data=payload)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        frame_start = self._action_frame_cursor
        self._action_frame_cursor = self._primitives.recorded_frame_count()
        record = robocasa_tools.dump_state(
            self._primitives,
            self._state,
            log={"command": command, "result": result, "elapsed_s": elapsed_s},
        )
        if self._dashboard_events.enabled:
            try:
                frames = self._primitives.frame_slice(frame_start)
                if frames:
                    candidate = f"action_{command['action']}.mp4"
                    self._state.save(
                        candidate,
                        frames,
                        step=record.step_idx,
                        fps=20,
                    )
            except Exception as e:
                logger.warning(
                    "failed to save action clip for step %s: %s",
                    record.step_idx,
                    e,
                )
        out = robocasa_tools.view_env_state(record.step_idx, state=self._state)
        out.data["agent_elapsed_s"] = elapsed_s
        if getattr(self, "_stage_rubric_monitor", None) is not None:
            extras = record.extras or {}
            sr_window = self._stage_rubric_monitor.consume_window_for_step(
                record.step_idx,
                task_progress=extras.get("task_progress"),
                env_success=extras.get("success"),
            )
            if sr_window is not None:
                out.data["roborubric_window"] = sr_window
        if result.get("interrupted"):
            out.data.update(result)
        return out

    def init_primitives(
        self,
        *,
        runtime_kwargs: dict[str, Any],
    ) -> None:
        """Wipe stale run artifacts, build the primitives, dump step 0."""
        self._state.reset()

        from robots.robocasa.primitives import RoboCasaPrimitives

        primitives = RoboCasaPrimitives(
            check_cancelled=self.raise_if_cancelled,
            **runtime_kwargs,
        )
        # RoboCasaPrimitives initializes the environment in its constructor.
        # Keep the legacy evaluation call (where reset is disabled), but avoid
        # sampling and immediately discarding a second episode in exploration.
        if self._mode == "evaluation":
            primitives.reset()
        primitives.start_recording()
        self._action_frame_cursor = primitives.recorded_frame_count()
        if getattr(self, "_stage_rubric_monitor", None) is not None:
            self._stage_rubric_monitor.reset_episode()
        record = robocasa_tools.dump_state(primitives, self._state, log=None)
        try:
            self._state.save(
                "success_criteria.md",
                primitives.dump_success_criteria(),
                step=None,
            )
        except Exception as e:
            logger.warning("failed to save success_criteria.md: %s", e)
        self._primitives = primitives
        if getattr(self, "_stage_rubric_monitor", None) is not None:
            primitives.set_stage_rubric_monitor(self._stage_rubric_monitor)
        self._publish_step(record)

    def close(self) -> None:
        """Flush the agent-side video buffer through ``EnvState``."""
        super().close()
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=20)
        except Exception as e:
            logger.warning("failed to save episode video: %s", e)

    def solved(self) -> bool:
        """Return the success value from the final recorded environment state."""
        record = self._state.latest_record()
        return bool(record is not None and record.extras.get("success", False))

    def write_recipe(self, recipe_tag: str) -> str:
        """Write the RoboCasa recipe JSONL from the dumped state trace."""
        return robocasa_tools.write_recipe_from_states(
            self._state,
            recipe_tag,
            output_dir=get_output_dir() if self._mode == "exploration" else None,
        )
