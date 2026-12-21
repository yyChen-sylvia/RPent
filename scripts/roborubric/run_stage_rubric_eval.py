#!/usr/bin/env python3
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

"""Evaluation queue runner for RoboCasa365 Composite-Seen + StageRubricMonitor (v2.1).

Supports single-episode and multi-worker queue execution across the three controlled
evaluation arms sharing identical environment feedback, fixed ``RLDX_MAX_CHUNKS=40``,
and paired ``PYTHONHASHSEED`` initial scenes:

  - ``arm0``: Baseline without visual process monitoring (``mode=off``)
  - ``arm1``: Generic 5-level RoboReward monitor + v2.1 compact calibration & anomaly stop (``mode=rgen``)
  - ``arm2``: Sticky 1-Demo macro anchor + selective English dynamic rubric + v2.1 guards (``mode=dynamic``)
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
TARGET50_PATH = REPO_ROOT / "robots" / "robocasa" / "eval" / "target50.json"
DEFAULT_ANCHOR_FILE = ASSETS_DIR / "rubrics_seen80_1demo.jsonl"
DEFAULT_SEEDS_FILE = ASSETS_DIR / "scene-hash-seeds.json"

# Standard Composite-Seen benchmark subsets (16 tasks x 5 seeds = 80 cases).
S32_SEED1 = [f"case{i:02d}" for i in range(1, 80, 5)]
S32_SEED2 = [f"case{i:02d}" for i in range(2, 81, 5)]
S32 = S32_SEED1 + S32_SEED2

P24 = [
    "case01", "case02", "case03", "case04", "case06", "case07",
    "case11", "case12", "case16", "case17", "case21", "case22",
    "case23", "case24", "case26", "case27", "case31", "case32",
    "case36", "case37", "case57", "case58", "case61", "case62",
]
SMOKE3 = ["case21", "case31", "case51"]
ALL80 = [f"case{i:02d}" for i in range(1, 81)]

ARM_PRESETS: dict[str, dict[str, Any]] = {
    "arm0": {
        "stage_rubric_mode": "off",
        "compact": False,
        "anomaly_stop": False,
        "use_default_anchor": False,
    },
    "arm1": {
        "stage_rubric_mode": "rgen",
        "compact": True,
        "anomaly_stop": True,
        "use_default_anchor": False,
    },
    "arm2": {
        "stage_rubric_mode": "dynamic",
        "compact": True,
        "anomaly_stop": True,
        "use_default_anchor": True,
    },
}

_LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _LOG_LOCK:
        print(f"[{ts}] {msg}", flush=True)


def load_composite_seen_cases(target50_path: Path = TARGET50_PATH) -> dict[str, dict[str, Any]]:
    """Build the canonical ``case01..case80`` mapping from ``target50.json``."""
    data = json.loads(target50_path.read_text(encoding="utf-8"))
    split = data["splits"]["composite_seen"]
    cases: dict[str, dict[str, Any]] = {}
    idx = 0
    for task in split["tasks"]:
        for seed in split["seeds"]:
            idx += 1
            cid = f"case{idx:02d}"
            cases[cid] = {
                "case_id": cid,
                "task": str(task),
                "seed": int(seed),
                "split": "target",
            }
    return cases


def _has_real_actions(result_path: Path) -> bool:
    """Filter out zero-action transient MCP glitches (``len(steps) <= 1``)."""
    st_path = result_path.with_name("states.json")
    if not st_path.is_file():
        return False
    try:
        steps = json.loads(st_path.read_text(encoding="utf-8")).get("steps", [])
        return len(steps) > 1
    except Exception:
        return False


def _is_valid_result(result_path: Path) -> dict[str, Any] | None:
    if not result_path.is_file():
        return None
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if payload.get("valid") is True and _has_real_actions(result_path):
        return payload
    return None


def collect_valid_cases(output_dir: Path, target_set: set[str]) -> dict[str, dict[str, Any]]:
    """Scan ``output_dir`` for already-completed valid episodes to support resume."""
    found: dict[str, dict[str, Any]] = {}
    if not output_dir.is_dir():
        return found
    for cid in sorted(target_set):
        case_dir = output_dir / cid
        if not case_dir.is_dir():
            continue
        candidates = [
            case_dir / "result.json",
            case_dir / "repeat01" / "result.json",
            *sorted(case_dir.glob("attempt_*/result.json")),
        ]
        for rpath in candidates:
            payload = _is_valid_result(rpath)
            if payload is not None:
                found[cid] = {
                    "valid": True,
                    "success": bool(payload.get("success") is True),
                    "result_path": str(rpath),
                }
    return found


def check_health(url: str) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def check_tcp_endpoint(endpoint_url: str) -> bool:
    parsed = urlsplit(endpoint_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=5):
            return True
    except Exception:
        return False


def wait_services(sr_health_url: str | None, vla_endpoint: str) -> None:
    while True:
        ok_sr = True if sr_health_url is None else check_health(sr_health_url)
        ok_vla = check_tcp_endpoint(vla_endpoint)
        if ok_sr and ok_vla:
            return
        log(
            f"Waiting 15s for services (roborubric={ok_sr}, vla[{vla_endpoint}]={ok_vla})..."
        )
        time.sleep(15)


def resolve_effective_config(args: argparse.Namespace) -> dict[str, Any]:
    """Merge ``--arm`` presets with any explicit CLI overrides."""
    preset = ARM_PRESETS[args.arm] if args.arm else None
    mode = args.stage_rubric_mode or (preset["stage_rubric_mode"] if preset else "off")
    if args.compact is not None:
        compact = bool(args.compact)
    else:
        compact = bool(preset["compact"]) if preset else (mode != "off")
    if args.anomaly_stop is not None:
        anomaly_stop = bool(args.anomaly_stop)
    else:
        anomaly_stop = bool(preset["anomaly_stop"]) if preset else (mode != "off")

    anchor_file = args.anchor_file
    if not anchor_file and preset and preset["use_default_anchor"]:
        anchor_file = str(DEFAULT_ANCHOR_FILE)
    anchor_path = Path(anchor_file).resolve() if anchor_file else None

    rr_endpoint = (args.roborubric_endpoint or "").strip()
    if mode != "off" and not rr_endpoint:
        rr_endpoint = "http://127.0.0.1:18181/v1/systemone"
    if mode == "off":
        rr_endpoint = ""

    return {
        "arm": args.arm or mode,
        "stage_rubric_mode": mode,
        "roborubric_endpoint": rr_endpoint,
        "anchor_file": str(anchor_path) if anchor_path is not None else "",
        "compact": compact,
        "anomaly_stop": anomaly_stop,
        "window_size": int(args.window_size),
        "checkpoints": str(args.checkpoints),
        "frame_layout": str(args.frame_layout),
    }


def build_episode_command_and_env(
    *,
    case: dict[str, Any],
    ep_dir: Path,
    vla_endpoint: str,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    scene_hash_seed: int | None,
) -> tuple[list[str], dict[str, str]]:
    """Build the ``rpent.cli.main`` invocation and environment for one episode."""
    cmd = [
        sys.executable,
        "-m",
        "rpent.cli.main",
        "--robot",
        "robocasa",
        "--planner",
        args.planner,
        "--task-name",
        case["task"],
        "--split",
        case["split"],
        "--seed",
        str(case["seed"]),
        "--am-endpoint",
        vla_endpoint,
        "--reasoning-effort",
        args.reasoning_effort,
        "--max-turns",
        str(args.max_turns),
        "--planner-timeout-s",
        str(args.timeout_s),
        "--memory-profile",
        args.memory_profile,
        "--output-dir",
        str(ep_dir),
    ]
    if args.model:
        cmd.extend(["--model", args.model])
    if args.memory_dir:
        cmd.extend(["--memory-dir", str(Path(args.memory_dir).resolve())])

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("MUJOCO_GL", "egl")
    env["RLDX_MAX_CHUNKS"] = str(args.rldx_max_chunks)
    env["RLDX_ACTION_STEPS_PER_CHUNK"] = str(args.rldx_action_steps)
    env["RLDX_SETTLE_PATIENCE"] = str(args.rldx_settle_patience)
    env["RPENT_CASE_ID"] = case["case_id"]
    if scene_hash_seed is not None:
        env["PYTHONHASHSEED"] = str(scene_hash_seed)

    env["RPENT_STAGE_RUBRIC_MODE"] = cfg["stage_rubric_mode"]
    env["RPENT_STAGE_RUBRIC_ENDPOINT"] = cfg["roborubric_endpoint"]
    env["RPENT_STAGE_RUBRIC_WINDOW_SIZE"] = str(cfg["window_size"])
    env["RPENT_STAGE_RUBRIC_CHECKPOINTS"] = cfg["checkpoints"]
    env["RPENT_STAGE_RUBRIC_FRAME_LAYOUT"] = cfg["frame_layout"]
    env["RPENT_STAGE_RUBRIC_ANCHOR_FILE"] = cfg["anchor_file"]
    env["RPENT_STAGE_RUBRIC_COMPACT"] = "1" if cfg["compact"] else "0"
    env["RPENT_STAGE_RUBRIC_ANOMALY_STOP"] = "1" if cfg["anomaly_stop"] else "0"
    return cmd, env


def run_one_episode(
    *,
    case: dict[str, Any],
    output_dir: Path,
    vla_endpoint: str,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    scene_hash_seed: int | None,
    attempt: int,
) -> tuple[bool, bool, float, str, Path]:
    cid = case["case_id"]
    ep_dir = output_dir / cid / f"attempt_{attempt:02d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    log_path = ep_dir / "runner.log"
    cmd, env = build_episode_command_and_env(
        case=case,
        ep_dir=ep_dir,
        vla_endpoint=vla_endpoint,
        cfg=cfg,
        args=args,
        scene_hash_seed=scene_hash_seed,
    )
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    wall = time.monotonic() - t0
    rpath = ep_dir / "result.json"
    if rpath.is_file():
        try:
            j = json.loads(rpath.read_text(encoding="utf-8"))
            is_valid = bool(j.get("valid") is True)
            if is_valid and not _has_real_actions(rpath):
                return False, False, wall, "zero_action_mcp_glitch", rpath
            return (
                is_valid,
                bool(j.get("success") is True),
                wall,
                str(j.get("termination_reason") or "unknown"),
                rpath,
            )
        except Exception as exc:
            return False, False, wall, f"bad_result_json:{exc}", rpath
    return False, False, wall, f"no_result_rc={proc.returncode}", rpath


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=("arm0", "arm1", "arm2"),
        default=None,
        help="Preset arm configuration (arm0=off, arm1=rgen v2.1, arm2=dynamic+1-demo v2.1).",
    )
    parser.add_argument(
        "--stage-rubric-mode",
        choices=("off", "rgen", "dynamic"),
        default=None,
        help="Override StageRubricMonitor mode directly.",
    )
    parser.add_argument(
        "--roborubric-endpoint",
        default=os.environ.get("RPENT_STAGE_RUBRIC_ENDPOINT", ""),
        help="RoboRubric /v1/systemone endpoint URL (default: http://127.0.0.1:18181/v1/systemone when enabled).",
    )
    parser.add_argument(
        "--vla-endpoints",
        default=os.environ.get("RPENT_VLA_ENDPOINTS", "http://127.0.0.1:18941"),
        help="Comma-separated RLDX VLA HTTP endpoints assigned round-robin across workers.",
    )
    parser.add_argument(
        "--anchor-file",
        default=os.environ.get("RPENT_STAGE_RUBRIC_ANCHOR_FILE", ""),
        help="1-Demo macro rubric JSONL file (defaults to assets/rubrics_seen80_1demo.jsonl for arm2).",
    )
    parser.add_argument(
        "--scene-hash-seeds",
        default=str(DEFAULT_SEEDS_FILE),
        help="JSON mapping case_id -> PYTHONHASHSEED for paired scenes (pass '' to disable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where manifest, episode outputs, and summary.json are saved.",
    )
    parser.add_argument(
        "--suite",
        choices=("smoke3", "p24", "s32", "all80"),
        default="p24",
        help="Composite-Seen case subset to run when --cases is omitted.",
    )
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated case IDs (e.g. case01 or case01,case21) overriding --suite.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stagger-s", type=int, default=5)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--retry-sleep-s", type=int, default=30)
    parser.add_argument("--planner", default="codex")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default="low",
    )
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--timeout-s", type=int, default=3600)
    parser.add_argument("--memory-profile", choices=("hf", "local"), default="hf")
    parser.add_argument("--memory-dir", default=None)
    parser.add_argument("--window-size", type=int, default=4)
    parser.add_argument("--checkpoints", default="15,28")
    parser.add_argument("--frame-layout", choices=("7plus1", "agentview8"), default="7plus1")
    parser.add_argument(
        "--compact",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable compact deduped window + truth-grounded calibration_note.",
    )
    parser.add_argument(
        "--anomaly-stop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable unilateral mid-call anomaly early-stop brake.",
    )
    parser.add_argument("--rldx-max-chunks", type=int, default=40)
    parser.add_argument("--rldx-action-steps", type=int, default=8)
    parser.add_argument("--rldx-settle-patience", type=int, default=999)
    parser.add_argument("--skip-service-check", action="store_true", default=False)
    parser.add_argument("--dry-run", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)

    cfg = resolve_effective_config(args)
    all_cases = load_composite_seen_cases()

    if args.cases.strip():
        target_cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    elif args.suite == "smoke3":
        target_cases = list(SMOKE3)
    elif args.suite == "p24":
        target_cases = list(P24)
    elif args.suite == "s32":
        target_cases = list(S32)
    else:
        target_cases = list(ALL80)

    unknown = [c for c in target_cases if c not in all_cases]
    if unknown:
        parser.error(f"Unknown Composite-Seen case ID(s): {unknown}")

    vla_endpoints = [u.strip() for u in args.vla_endpoints.split(",") if u.strip()]
    if not vla_endpoints:
        parser.error("--vla-endpoints must contain at least one endpoint URL")

    seeds_map: dict[str, int] = {}
    if args.scene_hash_seeds and args.scene_hash_seeds.strip():
        seeds_path = Path(args.scene_hash_seeds).resolve()
        seeds_map = {
            k: int(v)
            for k, v in json.loads(seeds_path.read_text(encoding="utf-8")).items()
        }

    if cfg["anchor_file"] and not Path(cfg["anchor_file"]).is_file():
        parser.error(f"Anchor file does not exist: {cfg['anchor_file']}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "planner": args.planner,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_turns": args.max_turns,
        "timeout_s": args.timeout_s,
        "memory_profile": args.memory_profile,
        "vla_endpoints": vla_endpoints,
        "rldx_max_chunks": args.rldx_max_chunks,
        "rldx_action_steps_per_chunk": args.rldx_action_steps,
        "rldx_settle_patience": args.rldx_settle_patience,
        "suite": args.suite if not args.cases.strip() else "custom",
        "cases": [all_cases[cid] for cid in target_cases],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    if args.dry_run:
        for idx, cid in enumerate(target_cases):
            vla_ep = vla_endpoints[idx % len(vla_endpoints)]
            cmd, _ = build_episode_command_and_env(
                case=all_cases[cid],
                ep_dir=output_dir / cid / "attempt_01",
                vla_endpoint=vla_ep,
                cfg=cfg,
                args=args,
                scene_hash_seed=seeds_map.get(cid),
            )
            print(f"[DRY-RUN {cid}] " + " ".join(cmd))
        return 0

    sr_health = (
        cfg["roborubric_endpoint"].rsplit("/v1/", 1)[0] + "/health"
        if cfg["stage_rubric_mode"] != "off" and cfg["roborubric_endpoint"]
        else None
    )

    target_set = set(target_cases)
    valid_map = collect_valid_cases(output_dir, target_set)
    pending = [c for c in target_cases if c not in valid_map]

    log(
        f"=== EVAL START arm={cfg['arm']} mode={cfg['stage_rubric_mode']} "
        f"(anchor={bool(cfg['anchor_file'])}, compact={cfg['compact']}, "
        f"anomaly_stop={cfg['anomaly_stop']}) | cases={len(target_cases)} | "
        f"effort={args.reasoning_effort} timeout={args.timeout_s}s | "
        f"workers={args.workers} | valid={len(valid_map)}/{len(target_cases)} "
        f"pending={len(pending)} ==="
    )

    q: queue.Queue[tuple[str, int]] = queue.Queue()
    for cid in pending:
        q.put((cid, 1))

    state_lock = threading.Lock()
    failed_cases: list[str] = []

    def worker(wid: int) -> None:
        if args.stagger_s > 0 and wid > 0:
            time.sleep(wid * args.stagger_s)
        vla_ep = vla_endpoints[wid % len(vla_endpoints)]
        while True:
            try:
                cid, attempt = q.get_nowait()
            except queue.Empty:
                return
            try:
                if not args.skip_service_check:
                    wait_services(sr_health, vla_ep)
                log(f"[W{wid} {vla_ep}] START {cid} (attempt {attempt})")
                valid, succ, wall, reason, rpath = run_one_episode(
                    case=all_cases[cid],
                    output_dir=output_dir,
                    vla_endpoint=vla_ep,
                    cfg=cfg,
                    args=args,
                    scene_hash_seed=seeds_map.get(cid),
                    attempt=attempt,
                )
                with state_lock:
                    if valid:
                        valid_map[cid] = {
                            "valid": True,
                            "success": succ,
                            "result_path": str(rpath),
                        }
                        n_valid = len(valid_map)
                        n_succ = sum(1 for v in valid_map.values() if v.get("success"))
                        log(
                            f"[W{wid} {vla_ep}] DONE  {cid} VALID succ={succ} "
                            f"({wall:.1f}s, {reason}) | progress={n_valid}/{len(target_cases)} "
                            f"SR={n_succ}/{n_valid} ({100.0 * n_succ / n_valid:.1f}%)"
                        )
                    else:
                        log(
                            f"[W{wid} {vla_ep}] FAIL  {cid} INVALID "
                            f"({wall:.1f}s, {reason}, attempt={attempt}/{args.max_attempts})"
                        )
                        if attempt < args.max_attempts:
                            time.sleep(max(0, args.retry_sleep_s))
                            q.put((cid, attempt + 1))
                        else:
                            failed_cases.append(cid)
            finally:
                q.task_done()

    threads = [
        threading.Thread(target=worker, args=(i,), daemon=True)
        for i in range(max(1, args.workers))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    n_valid = len(valid_map)
    n_succ = sum(1 for v in valid_map.values() if v.get("success"))
    summary = {
        "arm": cfg["arm"],
        "mode": cfg["stage_rubric_mode"],
        "planned": len(target_cases),
        "valid": n_valid,
        "success": n_succ,
        "success_rate": round(n_succ / max(1, n_valid), 4),
        "exhausted": failed_cases,
        "cases": valid_map,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    log(
        f"=== EVAL FINISHED arm={cfg['arm']} mode={cfg['stage_rubric_mode']} | "
        f"VALID={n_valid}/{len(target_cases)} | SR={n_succ}/{max(1, n_valid)} "
        f"({100.0 * n_succ / max(1, n_valid):.1f}%) | exhausted={failed_cases} ==="
    )
    return 0 if not failed_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
