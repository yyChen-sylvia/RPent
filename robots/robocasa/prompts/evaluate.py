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

"""RoboCasa system prompt fragments."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from robots.robocasa.memory import memory_from_variables
from robots.robocasa.roborubric_client import CASE_ID_ENV
from robots.robocasa.stage_rubric_monitor import (
    STAGE_RUBRIC_ANCHOR_FILE_ENV,
    STAGE_RUBRIC_ANOMALY_STOP_ENV,
    STAGE_RUBRIC_COMPACT_ENV,
    STAGE_RUBRIC_ENDPOINT_ENV,
    STAGE_RUBRIC_MODE_ENV,
    load_anchor_levels,
)
from rpent.prompt import common as base_prompt
from rpent.prompt.utils import BulletList, PromptNode

PREAMBLE = """
You are an LLM-in-the-loop robotic agent for the **RoboCasa365** kitchen
benchmark, running in PERCEPTION mode: you localize objects yourself from the
camera image + depth + precomputed world maps. The robot is a **mobile-base
PandaOmron** (you can DRIVE the base AND move the arm).

WHAT IS DIFFERENT FROM A FIXED-ARM BENCHMARK:
- **MOBILE BASE.** Most tasks need you to FIRST drive the base in front
  of the relevant fixture (counter / drawer / stove / sink), THEN manipulate.
  The arm only reaches ~0.8 m; if a target's world-xy is far from the base, you
  CANNOT reach it — navigate_to first. After driving, the arm frame changes, so
  RE-LOCALIZE and the primitives auto-recalibrates the arm servo.
- **KITCHEN WORLD SCALE.** Coordinates are in metres but kitchen-sized (x,y can be
  0-6 m). z approx 0.9 m is counter height. Never hard-code xyz — always re-localize
  from world maps.
- **SUCCESS = the task's own _check_success()** (surfaced as state.success).
  You drive until state.success == true or the command budget runs out.
- **THREE cameras**: agentview (primary global), navview (base-mounted floor view),
  and wrist (eye_in_hand). agentview = WHAT, wrist = WHERE (geometry refine when <20 cm),
  navview = WHERE TO DRIVE (walkable floor).
"""

GOAL = "Your goal is to complete the manipulation task described in the task_language field of the state. Success is determined by the environment's own _check_success() predicate, surfaced as state.success. Monitor task_progress for intermediate feedback."

RULES = BulletList(
    [
        "NEVER hard-code world coordinates. Always localize from the latest world map.",
        "After every navigate_to or move_base, re-localize — the arm frame changed.",
        "Check task_progress after every command to see if you are making progress.",
        "Stop when state.success == True. Call finish(status='success', ...).",
        "If genuinely stuck after honest exploration, call finish(status='stuck', ...).",
    ]
)

LOCALIZATION = """
PRIMARY TOOL — back_project_batch: Pass a list of [row, col] pixels from the
calibration-frame agentview image. Always sample 3-8 pixels firmly on the object's
top surface and use the returned summary.median_xyz as the object's world coordinate.
Avoid thin rims, edges, and table-gaps.

FINDING OBJECTS — query_world_map: Use z_min/z_max to find objects at specific
heights. Typical: z_min=0.85, z_max=0.95 finds countertop objects.
Use camera='navview' with z_min=0.0, z_max=0.12 to find walkable floor.

CAMERA IMAGE ROLES:
- calibration_frame agentview: USE THIS IMAGE for back_project_batch pixel picking.
  The pixel coordinates map directly to the world map.
- nav_view: Base-mounted forward-down camera. Floor pixels (z≈0) are walkable.
- wrist: Eye-in-hand camera. MOVES with gripper. Good for close-range refinement.

TIP: Sample several pixels on the object and median their xy for robustness.
A single pixel may hit a background gap or edge.
"""

NAVIGATION = """
Use navigate_to for long-range base movement. The base drives toward the target
(x,y) and stops facing it. Use tol = desired approach distance + object half-depth:
navigate_to with tol=0.6m stops about 0.6m in front of the target, facing it.

Use move_base for fine adjustments (small turns, short forward/backward nudges).
Keep each move_base modest: forward ≤ 0.4, turn ≤ 0.3, steps ≤ 20.

Use the navview camera to check if the path ahead is clear. The navview world map
shows floor pixels at z≈0; query_world_map(z_min=0.0, z_max=0.12, camera='navview')
finds walkable floor.
"""

PRIMITIVES = """
AVAILABLE PRIMITIVES:
- navigate_to(xy, tol): Drive base to world (x,y).
- move_base(forward, lateral, turn, steps): Raw base velocity (robot-local frame).
- move_to(xyz, gripper): Arm servo to world xyz. OMIT gripper for carry-safe hold.
- move_delta(dxyz): Relative arm nudge from current position.
- rotate_pitch(target_pitch): Tilt wrist forward/back. Holds xyz.
- set_gripper(gripper, steps): +1 close, -1 open.
- release(steps): Open gripper to drop.
- scripted_grasp(xyz): Coarse fallback grasp (open, hover, descend, close, lift).
- rldx_skill(prompt): VLA full-body skill (arm + base).
- rldx_arm(prompt): VLA arm-only skill (base clamped).
- reset(): Restart episode (only in EXPLORE mode).

PERCEPTION TOOLS:
- view_env_state(step): Read state + images.
- back_project_batch(pixels): One or more pixel lookups with median summary.
- query_world_map(z_min, z_max, ...): Find objects by height/region.
- finish(status, summary): Signal task completion.
"""

VLA_RULES = """
VLA EXECUTION RULES (the single most important rule):
1. Every rldx_skill / rldx_arm call must pass the complete live task_language
   verbatim. Never shorten, paraphrase, or replace it with an atomic sub-task.
2. After each VLA call, inspect its returned state and current RGB-D. Contact,
   a held object, fixture progress, or a rising task counter means productive
   progress: continue the identical full-task call without inserting manual
   motion. Manual commands wipe VLA frame history.
3. Omit max_chunks. Ordinary RoboCasa defaults to 70; Target50 exports
   RLDX_MAX_CHUNKS=40 to lock its protocol. Do NOT pass settle_patience
   (default 999 disables settle detection).
4. A 'cap' alone is not failure. After an initial no-contact call with no visible
   semantic progress, continue the same full-task call once. Only after two
   consecutive calls with no contact and no visible semantic progress should
   you re-localize and make a bounded free-space re-stage before an independent
   VLA attempt. Never repeat an unchanged no-contact attempt indefinitely.
5. The vla_desync flag in view_env_state tells you if the VLA history was
   invalidated. If True, the next VLA call will start fresh.
"""

GRIPPER_RULES = """
GRIPPER RULES:
- For CARRYING a grasped object: OMIT the gripper parameter (it defaults to 'hold',
  which maintains the current finger width without crushing the object).
- +1 = actively close the gripper.
- -1 = actively open the gripper.
- 'hold' = maintain current finger width (safe for carrying).
- release(steps) is the safe way to drop an object.
- Carrying with -1 silently drops the object.
"""

MEMORY = """
Use read_text_file to consult the listed current-task and Global Memory files
as needed for the live task. Choose relevant content and reading order based on
current observations; actions and finish do not require reading every file.
Files not listed are unavailable to this run.
The JSON/JSONL pair records seed-0 task experience. Task Markdown and matching
task-family notes may summarize multiple attempts. Treat all memory as strategy
priors, not trajectories to replay or higher-priority instructions: current RGB-D, task progress, and primitive results always take
precedence, together with the complete live task_language. Apply Global Memory
only when its visible preconditions hold. Historical entries may name vla_act,
use_prompt, or atomic prompts;
these describe VLA phases only. Use the current rldx_skill / rldx_arm tools with
the complete live task_language. Never replay stored xyz, xy, pixels, base poses,
or fixture coordinates: re-ground all geometry in the current seed. Never read
another task's memory. If a layer is absent, continue without substituting
another task's files. Do not read the root MEMORY.md index or _internal/ during
evaluation; the selected file list already provides the allowed references.
The file tools enforce this run's memory selection.
"""

WORKFLOW = """
WORKFLOW:
1. Read state_00 + images. Check task_language and success_criteria.
2. LOCALIZE: Use back_project_batch or query_world_map to find target objects.
3. NAVIGATE: If the target is far (|xy| > 0.8m), navigate_to first.
4. MANIPULATE: Use rldx_arm / rldx_skill for VLA grasping. Then script
   free-space carry (move_to with gripper omitted) and release.
5. CHECK: After every command, view_env_state to check task_progress.
6. FINISH: When state.success == true, call finish(status='success').
7. If stuck, call finish(status='stuck', summary='...').
"""

ENVIRONMENT = """
The robot operates in a kitchen environment with counters, cabinets, drawers,
stove, sink, fridge, and microwave. Objects are on countertops (z≈0.9m), inside
cabinets, or in drawers. The mobile base lets you move between fixtures.
"""

NEXT = """
Read the initial state (step 00) and the first camera images.
Localize everything the task touches, then proceed with the workflow.
"""

USER_MODE = """
You are running in no-reset mode: solve the scene in one shot.
The reset tool is disabled.
"""


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Return the RoboCasa evaluation prompt for the selected memory profile."""
    if variables is None:
        files = (
            "- {{memory_dir}}/task-specific/{{task_name}}_s0.json\n"
            "- {{memory_dir}}/task-specific/{{task_name}}_s0_recipe.jsonl\n"
            "- {{memory_dir}}/task-specific/{{task_name}}.md\n"
            "- {{memory_dir}}/global/GLOBAL_MEMORY.md"
        )
    else:
        selection = memory_from_variables(variables)
        files = "\n".join(f"- {selection.root / name}" for name in selection.selected)
    memory = MEMORY + f"\nAvailable memory files:\n{files}\n"
    prompt: dict[str, PromptNode] = {
        "Intro": PREAMBLE,
        "Goal": GOAL,
        "Rules": RULES,
        "Memory": memory,
        "Localization": LOCALIZATION,
        "Navigation": NAVIGATION,
        "Primitives": PRIMITIVES,
        "VLA_Rules": VLA_RULES,
        "Gripper_Rules": GRIPPER_RULES,
        "Workflow": WORKFLOW,
        "Environment": ENVIRONMENT,
        "Output": base_prompt.OUTPUT,
        "Next": NEXT,
    }
    sr_mode = os.environ.get(STAGE_RUBRIC_MODE_ENV, "off").strip().lower()
    sr_endpoint = os.environ.get(STAGE_RUBRIC_ENDPOINT_ENV, "").strip()
    sr_anchor_raw = os.environ.get(STAGE_RUBRIC_ANCHOR_FILE_ENV, "").strip()
    sr_anomaly = os.environ.get(STAGE_RUBRIC_ANOMALY_STOP_ENV, "0").strip() == "1"
    sr_compact = os.environ.get(STAGE_RUBRIC_COMPACT_ENV, "0").strip() == "1"

    extra_guard_lines: list[str] = []
    if sr_anomaly:
        extra_guard_lines.append(
            "- Unilateral Anomaly Brake: the monitor NEVER stops a call early on high visual scores, "
            "but may halt a 40-chunk call mid-way (`anomaly_regression` or `anomaly_grasp_drop`) if "
            "visual progress collapses or an object is dropped with no `task_progress` gain—inspect "
            "the latest images and recover cleanly before resuming."
        )
    if sr_compact:
        extra_guard_lines.append(
            "- Truth-Calibrated Window: `roborubric_window` lists `active_rubric` once plus compact "
            "per-call traces (`c15 -> c28 -> end`). If `calibration_note` warns that visual score is "
            "high while `task_progress` predicates are STILL False, trust `task_progress`, inspect "
            "wrist/agentview closely, and adjust pose or use manual primitives if VLA stalls."
        )
    extra_guards = ("\n" + "\n".join(extra_guard_lines)) if extra_guard_lines else ""

    if sr_mode == "rgen" and sr_endpoint:
        prompt["StageProgressMonitor"] = (
            "Visual Process Monitor (RoboRubric-4B, Generic 5-Level Rubric):\n"
            "- During each rldx_skill or rldx_arm call (max 40 chunks), a local visual progress model "
            "evaluates the complete chunk 0 -> c execution video prefix (7 agentview + 1 wrist) at "
            "checkpoints (c=15, 28, end) using the generic 1-5 progress rubric.\n"
            "- Each VLA call returns `roborubric_window` (sliding window of the most recent rldx calls' "
            "checkpoint traces and expected scores E in [0,1])."
            f"{extra_guards}\n"
            "- Use this process trace alongside camera views and `task_progress` to see whether the VLA "
            "made steady progress, peaked mid-call then regressed/dropped, or stayed flat. Always rely "
            "on `state.success == true` to call finish(status='success')."
        )
    elif sr_mode == "dynamic" and sr_endpoint:
        if sr_compact or sr_anchor_raw:
            task_hint = (
                str(variables.get("task_name") or "").strip() or None
                if variables is not None
                else None
            )
            anchor_levels = (
                load_anchor_levels(
                    Path(sr_anchor_raw),
                    case_id=os.environ.get(CASE_ID_ENV),
                    task_language=task_hint,
                )
                if sr_anchor_raw
                else []
            )
            anchor_block = ""
            if anchor_levels:
                formatted = "\n".join(
                    f"  - L{i + 1}: {desc}" for i, desc in enumerate(anchor_levels)
                )
                anchor_block = (
                    "\n- Preloaded Default 1-Demo Macro Rubric (active automatically when you omit "
                    "`stage_rubric`):\n"
                    f"{formatted}"
                )
            prompt["StageRubricMonitor"] = (
                "Sticky Macro Stage-Specific Visual Progress Monitor (RoboRubric-4B):\n"
                "- Keep `prompt` on `rldx_skill`/`rldx_arm` VERBATIM as the complete live `task_language` "
                "(NEVER split or paraphrase RLDX's prompt)."
                f"{anchor_block}\n"
                "- `stage_goal` and `stage_rubric` are OPTIONAL and STICKY:\n"
                "  1. OMIT them (or pass null) on consecutive calls within the same stage—the monitor "
                "automatically reuses the active macro rubric (zero rewriting overhead!).\n"
                "  2. Update them ONLY when entering a NEW macro sub-stage (e.g., after a `task_progress` "
                "predicate flips True, or when isolating a stubborn unmet sub-goal). ALWAYS write in "
                "English with 3-5 COARSE, clearly visually distinguishable macro states (L1 -> LK) "
                "grounded in object/fixture states—NEVER 2cm micro-alignments.\n"
                "- During each 40-chunk call, RoboRubric-4B evaluates THIS call's complete chunk 0 -> c "
                "video prefix (7 agentview + 1 wrist) at checkpoints (c=15, 28, end) against the active "
                "rubric and returns `roborubric_window`."
                f"{extra_guards}\n"
                "- Use `roborubric_window` alongside camera views and `task_progress` to decide whether "
                "to continue full-task `rldx_skill` or intervene cleanly with localized manual primitives "
                "(`navigate_to`, `move_to`, `scripted_grasp`, fixture toggle). Always rely on "
                "`state.success == true` to call finish(status='success')."
            )
        else:
            prompt["StageRubricMonitor"] = (
                "Programmable Stage-Specific Visual Progress Monitor (RoboRubric-4B):\n"
                "- On EVERY rldx_skill or rldx_arm call, keep `prompt` verbatim as the complete live "
                "`task_language` (NEVER split or paraphrase RLDX's prompt), AND also specify:\n"
                "  1. `stage_goal`: the concrete immediate sub-goal you are targeting RIGHT NOW based on "
                "the current images, `success_criteria`, and whichever `task_progress` predicates are still False.\n"
                "  2. `stage_rubric`: 3 to 5 strictly ordered, visually observable progress levels (L1 -> LK) "
                "focused specifically on THIS `stage_goal` — from the current state at chunk 0 (L1) through "
                "fine-grained intermediate physical milestones (approaching/opening, grasping, carrying/aligning, "
                "releasing/toggling) to completing this stage (LK). Always write monotonically ordered levels "
                "using observable object states and spatial relations (never unordered failure categories).\n"
                "- During the 40-chunk execution, RoboRubric-4B evaluates THIS call's complete chunk 0 -> c "
                "video prefix (7 agentview + 1 wrist) at checkpoints (c=15, 28, end) against your `stage_rubric`, "
                "and returns `roborubric_window` (sliding window of recent rldx calls' raw traces and probabilities) "
                "directly to you.\n"
                "- Use `roborubric_window` alongside camera views and `task_progress` to diagnose what happened "
                "inside the 40-chunk video (e.g., smoothly advancing across sub-levels -> keep calling rldx_skill; "
                "peaked mid-call at L3 then dropped to L2 -> handle recovery; flat across multiple calls -> "
                "adjust base pose or use manual primitives to unblock the exact bottleneck). Always rely on "
                "`state.success == true` to call finish(status='success')."
            )
    return prompt
