# StageRubricMonitor (v2.1) for RoboCasa365

`StageRubricMonitor` integrates a frozen, zero-finetune visual progress model
(RoboRubric-4B via `/v1/systemone`) into RPent's RoboCasa closed-loop VLA
execution (`rldx_skill` / `rldx_arm`) while preserving real-world physical
irreversibility (no simulator rollback) and a fixed VLA chunk budget
(`RLDX_MAX_CHUNKS=40`, 8 action steps/chunk).

## Architecture

1. **In-Call Prefix + Wrist Sampling (`7+1` layout)**
   - At the start of each `rldx_skill` / `rldx_arm` call, the monitor records
     `call_frame_start = primitives.recorded_frame_count()`.
   - At mid-call checkpoints (`c=15, 28`) and call end (`c=40`, `settled`, or
     interrupt), it uniformly samples up to `7` third-person `agentview` frames
     from `[call_frame_start, now]` and appends `1` live `256x256` `wrist`
     close-up frame (`<= 8` images total).
   - Queries `/v1/systemone` (`type="score"`) for a discrete K-level probability
     distribution $p = (p_0, \dots, p_{K-1})$, computing expected progress
     $E \in [0, 1]$, top-level probability $p_K$, and mode level $\hat{g}$.
   - Immediately yields on environment success (`stop_on_success` takes priority).

2. **Two Monitoring Modes**
   - **`rgen` (Arm 1-v2.1)**: Generic 5-level RoboReward rubric (`1 - No Success`
     through `5 - Perfect Completion`). Does not alter tool schemas.
   - **`dynamic` (Arm 2-v2.1)**: Preloads a task-specific 1-Demo macro rubric
     from `scripts/roborubric/assets/rubrics_seen80_1demo.jsonl` and exposes
     optional, **sticky** `stage_goal` and `stage_rubric` arguments on
     `rldx_skill` / `rldx_arm`. Omitting them reuses the active rubric with zero
     rewrite overhead; optional updates are validated as ASCII English.

3. **Compact Truth-Calibrated Window (`W=4`)**
   - Attaches `roborubric_window` to `get_env_state()` after each VLA call,
     showing `active_rubric` once at the top level and single-line checkpoint
     traces (`c15:2/4(0.40) -> c28:3/4(0.66) -> c40:3/4(0.67)`).
   - When `env_success` is `False`, `task_progress` did not gain any satisfied
     predicates, unmet predicates remain, and visual progress is high
     (`E >= 0.80` or `pred_grade == K`), attaches a `calibration_note` listing
     the unmet predicates to counter visual over-optimism.

4. **Unilateral Mid-Call Anomaly Brake (`anomaly_stop`)**
   - **Never** stops early on high progress.
   - At mid-call checkpoints (`c >= 24`, non-final) when `task_progress` has not
     improved, halts early ONLY on:
     - `anomaly_regression`: prior peak $E \ge 0.65$ and drop $\ge 0.30$
     - `anomaly_grasp_drop`: object grasped earlier in the call, no longer held,
       current $E < 0.45$, and drop $\ge 0.12$
   - All checkpoint scores and interrupt events are logged to
     `<episode_dir>/decision/stage_rubric_events.jsonl`.

## Key Files

| Path | Role |
|---|---|
| `robots/robocasa/roborubric_client.py` | Lightweight `/v1/systemone` score client, lazy PNG encoder, and anchor rubric JSONL loader |
| `robots/robocasa/stage_rubric_config.py` | Typed `StageRubricConfig` dataclass with boundary env parsing and validation |
| `robots/robocasa/stage_rubric_monitor.py` | Core `StageRubricMonitor` and sticky dynamic `rldx_skill` / `rldx_arm` tools |
| `robots/robocasa/rldx_skill.py` | Per-chunk `on_chunk_end` hook with unilateral early-stop support |
| `robots/robocasa/primitives.py` | `start_call` / `finish_call` lifecycle around `run_rldx_skill()` |
| `robots/robocasa/toolkit.py` | Monitor initialization via `StageRubricConfig`, dynamic tool registration, `roborubric_window` injection |
| `robots/robocasa/prompts/stage_rubric.py` | Dedicated prompt templates, scorer rubrics, tool docstrings, and `stage_rubric_prompt_section()` |
| `robots/robocasa/prompts/evaluate.py` | Composes `StageProgressMonitor` / `StageRubricMonitor` via `stage_rubric_prompt_section()` |
| `scripts/roborubric/run_stage_rubric_eval.py` | Single-episode and multi-worker evaluation runner |
| `scripts/roborubric/audit_stage_rubric.py` | Paired comparison, exact McNemar test, task-family breadth, and RR4B telemetry audit |
| `scripts/roborubric/assets/rubrics_seen80_1demo.jsonl` | 1-Demo macro rubric anchors for all 80 Composite-Seen cases |
| `scripts/roborubric/assets/scene-hash-seeds.json` | Paired `PYTHONHASHSEED` mapping for reproducible Composite-Seen initial scenes |

## Prerequisites

1. **RPent + RoboCasa environment** installed and configured (including
   `ROBOCASA_ASSETS_PATH` and `MUJOCO_GL=egl`).
2. **RLDX VLA server(s)** reachable via `--vla-endpoints` (e.g.,
   `http://127.0.0.1:18941`).
3. **RoboRubric-4B server** exposing `/v1/systemone` and `/health` (required for
   `arm1` and `arm2`; not needed for `arm0`).
4. **Planner backend credentials** configured for your chosen `--planner`
   (e.g., `codex` or `api`).

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `RPENT_STAGE_RUBRIC_MODE` | `off` | `off`, `rgen`, or `dynamic` |
| `RPENT_STAGE_RUBRIC_ENDPOINT` | `""` | RoboRubric `/v1/systemone` URL |
| `RPENT_STAGE_RUBRIC_TIMEOUT_S` | `25.0` | HTTP request timeout in seconds |
| `RPENT_STAGE_RUBRIC_CHECKPOINTS` | `15,28` | Comma-separated mid-call chunk checkpoints |
| `RPENT_STAGE_RUBRIC_WINDOW_SIZE` | `4` | Number of recent VLA calls retained in `roborubric_window` |
| `RPENT_STAGE_RUBRIC_FRAME_LAYOUT` | `7plus1` | `7plus1` (7 agentview + 1 wrist) or `agentview8` |
| `RPENT_STAGE_RUBRIC_ANCHOR_FILE` | `""` | Path to 1-Demo macro rubric JSONL file |
| `RPENT_STAGE_RUBRIC_COMPACT` | `0` | `1` enables compact deduped window + `calibration_note` |
| `RPENT_STAGE_RUBRIC_ANOMALY_STOP` | `0` | `1` enables unilateral mid-call anomaly early-stop |
| `RPENT_CASE_ID` | `""` | Optional case ID (e.g. `case01`) for anchor rubric lookup |

## Reproducible Launch Commands

### Single-Episode Smoke Test

```bash
python scripts/roborubric/run_stage_rubric_eval.py \
  --arm arm2 \
  --cases case21 \
  --vla-endpoints http://127.0.0.1:18941 \
  --roborubric-endpoint http://127.0.0.1:18181/v1/systemone \
  --output-dir ./runs/smoke-arm2 \
  --reasoning-effort low
```

### Full 3-Arm Evaluation (`p24`, `s32`, or `all80`)

```bash
# Arm 0: Pure baseline (StageRubricMonitor off)
python scripts/roborubric/run_stage_rubric_eval.py \
  --arm arm0 \
  --suite all80 \
  --vla-endpoints http://127.0.0.1:18941,http://127.0.0.1:18942,http://127.0.0.1:18943 \
  --workers 3 --stagger-s 8 \
  --reasoning-effort low --timeout-s 3600 \
  --output-dir ./runs/arm0-seen80

# Arm 1-v2.1: Generic 5-level R_gen + compact truth calibration + anomaly stop
python scripts/roborubric/run_stage_rubric_eval.py \
  --arm arm1 \
  --suite all80 \
  --vla-endpoints http://127.0.0.1:18941,http://127.0.0.1:18942,http://127.0.0.1:18943 \
  --roborubric-endpoint http://127.0.0.1:18181/v1/systemone \
  --workers 3 --stagger-s 8 \
  --reasoning-effort low --timeout-s 3600 \
  --output-dir ./runs/arm1-v21-seen80

# Arm 2-v2.1 (recommended): 1-Demo sticky macro anchor + selective English dynamic rubric
python scripts/roborubric/run_stage_rubric_eval.py \
  --arm arm2 \
  --suite all80 \
  --vla-endpoints http://127.0.0.1:18941,http://127.0.0.1:18942,http://127.0.0.1:18943 \
  --roborubric-endpoint http://127.0.0.1:18181/v1/systemone \
  --anchor-file scripts/roborubric/assets/rubrics_seen80_1demo.jsonl \
  --workers 3 --stagger-s 8 \
  --reasoning-effort low --timeout-s 3600 \
  --output-dir ./runs/arm2-v21-seen80
```

Add `--dry-run` to inspect generated commands and write `manifest.json` without
starting episodes.

## Auditing Results

```bash
python scripts/roborubric/audit_stage_rubric.py \
  --arm0 ./runs/arm0-seen80 \
  --arm1 ./runs/arm1-v21-seen80 \
  --arm2 ./runs/arm2-v21-seen80 \
  --details \
  --json-out ./runs/audit_summary.json
```

## Unit Tests

```bash
pytest tests/unit_tests/robots/robocasa/test_stage_rubric_monitor.py
```
