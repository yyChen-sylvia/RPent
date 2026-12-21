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

"""Prompt templates and section builders for RoboCasa StageRubricMonitor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from robots.robocasa.roborubric_client import load_anchor_levels
from robots.robocasa.stage_rubric_config import StageRubricConfig
from rpent.prompt.utils import BulletList, PromptNode

# ---- RoboRubric scorer question templates ----

CUSTOM_SCORE_INSTRUCTIONS = (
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
    "2": (
        "2 - Minimal Progress: Final state shows a small but insufficient "
        "change toward the goal."
    ),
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

# ---- Planner system-prompt fragments ----

STAGE_PROGRESS_SECTION_TITLE = "StageProgressMonitor"
STAGE_RUBRIC_SECTION_TITLE = "StageRubricMonitor"

VERBATIM_PROMPT_RULE = (
    "Keep `prompt` on `rldx_skill`/`rldx_arm` VERBATIM as the complete live "
    "`task_language` (never split or paraphrase RLDX's prompt)."
)

ANOMALY_BRAKE_RULE = (
    "Unilateral Anomaly Brake: the monitor NEVER stops a call early on high visual "
    "scores, but may halt a 40-chunk call mid-way (`anomaly_regression` or "
    "`anomaly_grasp_drop`) if visual progress collapses or an object is dropped with "
    "no `task_progress` gain—inspect the latest images and recover cleanly before "
    "resuming."
)

TRUTH_CALIBRATED_WINDOW_RULE = (
    "Truth-Calibrated Window: `roborubric_window` lists `active_rubric` once plus "
    "compact per-call traces (`c15 -> c28 -> end`). If `calibration_note` warns that "
    "visual score is high while `task_progress` predicates are STILL False, trust "
    "`task_progress`, inspect wrist/agentview closely, and adjust pose or use manual "
    "primitives if VLA stalls."
)

RGEN_EVAL_RULE_TEMPLATE = (
    "During each `rldx_skill` or `rldx_arm` call (max 40 chunks), RoboRubric-4B "
    "evaluates the chunk 0 -> c video prefix ({layout_desc}) at checkpoints "
    "({checkpoints_desc}) using the generic 1-5 progress rubric and returns "
    "`roborubric_window` (sliding window of recent checkpoint traces and expected "
    "scores E in [0,1])."
)

RGEN_USE_TRACE_RULE = (
    "Use `roborubric_window` alongside camera views and `task_progress` to see "
    "whether the VLA made steady progress, peaked mid-call then regressed/dropped, "
    "or stayed flat. Always rely on `state.success == true` to call "
    "`finish(status='success')`."
)

DYNAMIC_EVAL_RULE_TEMPLATE = (
    "During each 40-chunk VLA call, RoboRubric-4B evaluates THIS call's complete "
    "chunk 0 -> c video prefix ({layout_desc}) at checkpoints ({checkpoints_desc}) "
    "against the active rubric and returns `roborubric_window`."
)

STICKY_ANCHOR_HEADER = (
    "Preloaded Default 1-Demo Macro Rubric (active automatically when you omit "
    "`stage_rubric`):"
)

STICKY_RUBRIC_RULE = (
    "`stage_goal` and `stage_rubric` are OPTIONAL and STICKY:\n"
    "1. OMIT them (or pass null) on consecutive calls within the same stage—the "
    "monitor automatically reuses the active macro rubric.\n"
    "2. Update them ONLY when entering a NEW macro sub-stage (e.g., after a "
    "`task_progress` predicate flips True, or when isolating a stubborn unmet "
    "sub-goal). Always write in English with 3-5 COARSE, clearly visually "
    "distinguishable macro states (L1 -> LK) grounded in object/fixture states—"
    "never 2cm micro-alignments."
)

PER_CALL_RUBRIC_RULE = (
    "On each `rldx_skill` or `rldx_arm` call, specify:\n"
    "1. `stage_goal`: the concrete immediate sub-goal targeted right now based on "
    "current images, `success_criteria`, and unmet `task_progress` predicates.\n"
    "2. `stage_rubric`: 3-5 strictly ordered, visually observable progress levels "
    "(L1 -> LK) from the current state at chunk 0 to completing this stage, using "
    "observable object states and spatial relations."
)

DYNAMIC_USE_TRACE_RULE = (
    "Use `roborubric_window` alongside camera views and `task_progress` to decide "
    "whether to continue full-task `rldx_skill` or intervene with localized manual "
    "primitives (`navigate_to`, `move_to`, `scripted_grasp`, fixture toggle). Always "
    "rely on `state.success == true` to call `finish(status='success')`."
)

# ---- Runtime feedback note templates ----

CALIBRATION_NOTE_TEMPLATE = (
    "Visual score reached high level ({last_pred}/{last_k}, E={last_e:.2f}) "
    "but simulator task_progress STILL has unmet predicates {unmet}. "
    "Do NOT assume the sub-goal succeeded; inspect wrist/agentview closely "
    "(e.g., faucet flow, contact duration, door/button latch, placement bounds) "
    "and adjust pose or use localized manual primitives if repeated VLA calls stall."
)

INTERRUPT_NOTE_TEMPLATE = (
    "VLA was halted early at chunk {chunk} ({reason}) to prevent further scene "
    "disruption. Inspect the latest images and recover cleanly before resuming."
)

# ---- Dynamic tool parameter & docstring templates ----

STICKY_STAGE_GOAL_DESC = (
    "OPTIONAL (sticky): English macro sub-goal ONLY when entering a NEW stage "
    "(e.g., after a task_progress predicate flips True). Omit/null to reuse "
    "the active rubric."
)

STICKY_STAGE_RUBRIC_DESC = (
    "OPTIONAL (sticky): 3-5 ordered ENGLISH macro visual progress levels (L1->LK) "
    "ONLY when switching to a NEW stage. Use coarse, clearly visible object states "
    "(never 2cm micro-alignments). Omit/null to reuse the active rubric."
)

PER_CALL_STAGE_GOAL_DESC = (
    "Concise immediate sub-goal/stage targeted by THIS 40-chunk VLA call "
    "(aligned to the currently unmet task_progress predicate)."
)

PER_CALL_STAGE_RUBRIC_DESC = (
    "3 to 5 ordered, visually observable progress levels (L1->LK) focused on THIS "
    "stage_goal, using concrete object states and spatial relations."
)

_COMMON_RLDX_ARGS_DOC = """\
prompt: Complete live task_language, copied verbatim (never split or paraphrase)
stage_goal: {stage_goal_doc}
stage_rubric: {stage_rubric_doc}
base_clip: {base_clip_doc}
max_chunks: Action-chunk budget (default 70; Target50 runtime locks RLDX_MAX_CHUNKS=40)
force_reset: Force VLA frame history reset (default False)
n_action_steps: Actions per VLA chunk (default 8)
settle_patience: Settle step budget before declaring done (default 999; do NOT set small)
settle_eps: Settle position tolerance, m (default 0.012)"""


def build_dynamic_rldx_tool_doc(*, is_arm_only: bool, sticky_optional: bool) -> str:
    """Build a focused Google-style docstring for dynamic ``rldx_skill`` / ``rldx_arm``.

    Args:
        is_arm_only: ``True`` for ``rldx_arm``, ``False`` for ``rldx_skill``.
        sticky_optional: ``True`` for sticky optional rubric schema, ``False``
            for required per-call rubric schema.

    Returns:
        Formatted Google-style docstring parsed by :func:`rpent.tools.tool`.
    """
    motion = (
        "base CLAMPED to small motions (base_clip=0.1 default)"
        if is_arm_only
        else "FULL base motion allowed (arm + mobile base)"
    )
    if sticky_optional:
        rubric_summary = (
            "`stage_goal` and `stage_rubric` are sticky/optional: omit them on "
            "consecutive calls within the same stage to reuse the active macro "
            "rubric, and update them in English only when switching stages."
        )
        stage_goal_doc = (
            "Optional English macro sub-goal (set only when switching stages; "
            "null reuses active)"
        )
        stage_rubric_doc = (
            "Optional 3-5 ordered English macro visual states (set only when "
            "switching stages; null reuses active)"
        )
    else:
        rubric_summary = (
            "Provide a focused `stage_goal` and ordered `stage_rubric` (3-5 "
            "observable levels) so RoboRubric-4B can evaluate this 40-chunk prefix."
        )
        stage_goal_doc = (
            "Concise immediate sub-goal targeted right now (aligned to unmet "
            "task_progress)"
        )
        stage_rubric_doc = (
            "Ordered list of 3-5 visually observable states from current state "
            "(L1) to stage completion (LK)"
        )
    base_clip_doc = (
        "Base motion magnitude cap (default 0.1 = small)"
        if is_arm_only
        else "Base motion magnitude cap (default null = no clamp)"
    )
    args_block = "\n".join(
        f"    {line}"
        for line in _COMMON_RLDX_ARGS_DOC.format(
            stage_goal_doc=stage_goal_doc,
            stage_rubric_doc=stage_rubric_doc,
            base_clip_doc=base_clip_doc,
        ).splitlines()
    )
    return (
        f"RLDX VLA closed-loop skill — {motion}. Pass the complete live "
        f"`task_language` verbatim in `prompt`. {rubric_summary}\n\n"
        f"Args:\n{args_block}\n"
    )


def _format_layout_desc(frame_layout: str) -> str:
    return "7 agentview + 1 wrist" if frame_layout == "7plus1" else "8 agentview"


def _format_checkpoints_desc(checkpoints: Sequence[int]) -> str:
    joined = ", ".join(str(c) for c in checkpoints)
    return f"c={joined}, end"


def _guard_items(config: StageRubricConfig) -> list[str]:
    items: list[str] = []
    if config.anomaly_stop:
        items.append(ANOMALY_BRAKE_RULE)
    if config.compact:
        items.append(TRUTH_CALIBRATED_WINDOW_RULE)
    return items


def _format_anchor_item(anchor_levels: Sequence[str]) -> str:
    formatted_levels = "\n".join(
        f"- L{idx + 1}: {desc}" for idx, desc in enumerate(anchor_levels)
    )
    return f"{STICKY_ANCHOR_HEADER}\n{formatted_levels}"


def stage_rubric_prompt_section(
    config: StageRubricConfig | None = None,
    *,
    variables: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, PromptNode] | None:
    """Build the optional StageRubricMonitor system-prompt section.

    Args:
        config: Pre-validated :class:`StageRubricConfig`. When ``None``, loaded
            from ``environ`` (or :data:`os.environ`).
        variables: Optional prompt template variables (used for ``task_name``
            anchor fallback when ``RPENT_CASE_ID`` is not set).
        environ: Optional environment mapping passed to
            :meth:`StageRubricConfig.from_env` when ``config`` is ``None``.

    Returns:
        ``(section_title, PromptNode)`` when monitoring is enabled, or ``None``
        when disabled.
    """
    cfg = config if config is not None else StageRubricConfig.from_env(environ)
    if not cfg.enabled:
        return None

    layout_desc = _format_layout_desc(cfg.frame_layout)
    checkpoints_desc = _format_checkpoints_desc(cfg.checkpoints)
    guards = _guard_items(cfg)

    if cfg.mode == "rgen":
        items = [
            RGEN_EVAL_RULE_TEMPLATE.format(
                layout_desc=layout_desc,
                checkpoints_desc=checkpoints_desc,
            ),
            *guards,
            RGEN_USE_TRACE_RULE,
        ]
        return STAGE_PROGRESS_SECTION_TITLE, BulletList(items)

    items = [VERBATIM_PROMPT_RULE]
    if cfg.sticky_optional:
        task_hint = (
            str(variables.get("task_name") or "").strip() or None
            if variables is not None
            else None
        )
        anchor_levels = load_anchor_levels(
            cfg.anchor_file,
            case_id=cfg.case_id,
            task_language=task_hint,
        )
        if anchor_levels:
            items.append(_format_anchor_item(anchor_levels))
        items.append(STICKY_RUBRIC_RULE)
    else:
        items.append(PER_CALL_RUBRIC_RULE)

    items.append(
        DYNAMIC_EVAL_RULE_TEMPLATE.format(
            layout_desc=layout_desc,
            checkpoints_desc=checkpoints_desc,
        )
    )
    items.extend(guards)
    items.append(DYNAMIC_USE_TRACE_RULE)
    return STAGE_RUBRIC_SECTION_TITLE, BulletList(items)
