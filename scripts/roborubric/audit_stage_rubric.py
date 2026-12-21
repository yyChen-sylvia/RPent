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

"""Audit and paired comparison script for StageRubricMonitor evaluation runs.

Computes per-arm success rates, task-family breadth, exact two-sided McNemar
p-values on paired cases, wall-clock duration, step/RLDX/turn statistics, and
RoboRubric-4B telemetry (queries, error count, mean latency, source mix, and
unilateral anomaly interrupts).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Compute exact two-sided McNemar p-value for discordant pairs ``(b, c)``."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _has_real_actions(result_path: Path) -> bool:
    st_path = result_path.with_name("states.json")
    if not st_path.is_file():
        return False
    try:
        steps = json.loads(st_path.read_text(encoding="utf-8")).get("steps", [])
        return len(steps) > 1
    except (OSError, json.JSONDecodeError, TypeError):
        return False


def _iter_result_files(spec: str) -> list[tuple[str, Path]]:
    """Discover ``(case_id, result.json)`` pairs from a directory or glob pattern."""
    roots = (
        [Path(p) for p in sorted(glob.glob(spec))]
        if any(ch in spec for ch in "*?[")
        else [Path(spec)]
    )
    out: list[tuple[str, Path]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for cdir in sorted(root.glob("case*")):
            if not cdir.is_dir():
                continue
            cid = cdir.name
            candidates = [
                cdir / "result.json",
                cdir / "repeat01" / "result.json",
                *sorted(cdir.glob("attempt_*/result.json")),
            ]
            for rpath in candidates:
                if rpath.is_file():
                    out.append((cid, rpath))
    return out


def _count_turns(ep_dir: Path, steps: list[dict[str, Any]]) -> int:
    """Count planner turns from wire logs if present, else fall back to action steps."""
    for wire_name in ("planner-wire", "wire"):
        wire_dir = ep_dir / wire_name
        if wire_dir.is_dir():
            reqs = list(wire_dir.glob("request_*.response*"))
            if reqs:
                return len(reqs)
    return max(0, len(steps) - 1)


def load_arm(
    spec: str, *, filter_zero_action: bool = True
) -> dict[str, dict[str, Any]]:
    """Load valid episode metrics for one evaluation arm."""
    found: dict[str, dict[str, Any]] = {}
    for cid, rpath in _iter_result_files(spec):
        try:
            res = json.loads(rpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if res.get("valid") is not True:
            continue
        if filter_zero_action and not _has_real_actions(rpath):
            continue

        ep_dir = rpath.parent
        row: dict[str, Any] = {
            "case_id": cid,
            "task": str(res.get("task_name", "")),
            "success": bool(res.get("success")),
            "term": str(res.get("termination_reason", "")),
            "wall_s": float(res.get("elapsed_s") or res.get("wall_s") or 0.0),
            "ep_dir": str(ep_dir),
        }

        st_path = ep_dir / "states.json"
        steps: list[dict[str, Any]] = []
        if st_path.is_file():
            try:
                steps = json.loads(st_path.read_text(encoding="utf-8")).get("steps", [])
            except (OSError, json.JSONDecodeError):
                steps = []
        row["steps"] = len(steps)
        row["has_task_progress"] = any(
            "task_progress" in (s.get("extras") or {}) for s in steps
        )
        acts = [
            (s.get("command") or {}).get("action")
            for s in steps
            if isinstance(s.get("command"), dict)
        ]
        row["rldx_calls"] = sum(1 for a in acts if a in ("rldx_skill", "rldx_arm"))
        row["turns"] = _count_turns(ep_dir, steps)

        sr_path = ep_dir / "decision" / "stage_rubric_events.jsonl"
        if sr_path.is_file():
            evs = [
                json.loads(line)
                for line in sr_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            queries = [e for e in evs if e.get("request_s") is not None]
            row["sr_queries"] = len(queries)
            row["sr_errors"] = sum(e.get("status") != "ok" for e in queries)
            row["sr_dynamic"] = sum(
                e.get("rubric_source") in ("astra_dynamic", "astra_dynamic_sticky")
                for e in queries
            )
            row["sr_anchor"] = sum(
                e.get("rubric_source") in ("demo1_anchor", "demo1_anchor_sticky")
                for e in queries
            )
            row["sr_rgen"] = sum(
                e.get("rubric_source") in ("rgen", "fallback_rgen") for e in queries
            )
            row["sr_anomalies"] = sum(
                e.get("event") == "anomaly_interrupt" for e in evs
            )
            row["sr_elapsed_s"] = round(
                sum(float(e.get("request_s") or 0.0) for e in queries), 3
            )
        else:
            row["sr_queries"] = 0
            row["sr_errors"] = 0
            row["sr_dynamic"] = 0
            row["sr_anchor"] = 0
            row["sr_rgen"] = 0
            row["sr_anomalies"] = 0
            row["sr_elapsed_s"] = 0.0

        found[cid] = row
    return found


def compute_arm_stats(data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate success rate, task breadth, cost, and RoboRubric telemetry for an arm."""
    n = len(data)
    if n == 0:
        return {"valid": 0}
    vals = list(data.values())
    succ = sum(int(v["success"]) for v in vals)
    by_task: dict[str, list[bool]] = defaultdict(list)
    for v in vals:
        by_task[v["task"]].append(bool(v["success"]))
    tasks_total = len(by_task)
    tasks_solved = sum(1 for outcomes in by_task.values() if any(outcomes))

    sr_q = sum(v["sr_queries"] for v in vals)
    sr_e = sum(v["sr_errors"] for v in vals)
    sr_t = sum(v["sr_elapsed_s"] for v in vals)
    return {
        "valid": n,
        "success": succ,
        "sr_pct": round(100.0 * succ / n, 2),
        "tasks_solved": tasks_solved,
        "tasks_total": tasks_total,
        "mean_wall_s": round(sum(v["wall_s"] for v in vals) / n, 1),
        "mean_steps": round(sum(v["steps"] for v in vals) / n, 1),
        "mean_rldx_calls": round(sum(v["rldx_calls"] for v in vals) / n, 1),
        "mean_turns": round(sum(v["turns"] for v in vals) / n, 1),
        "tp_visible": sum(bool(v["has_task_progress"]) for v in vals),
        "rr_queries": sr_q,
        "rr_errors": sr_e,
        "rr_mean_latency_s": round(sr_t / sr_q, 3) if sr_q else 0.0,
        "rr_dynamic": sum(v["sr_dynamic"] for v in vals),
        "rr_anchor": sum(v["sr_anchor"] for v in vals),
        "rr_rgen": sum(v["sr_rgen"] for v in vals),
        "rr_anomalies": sum(v["sr_anomalies"] for v in vals),
    }


def print_summary_row(label: str, stats: dict[str, Any]) -> None:
    """Print one formatted arm summary row to stdout."""
    if stats.get("valid", 0) == 0:
        print(f"{label:14s} | valid= 0")
        return
    n = stats["valid"]
    print(
        f"{label:14s} | valid={n:2d} | SR={stats['success']:2d}/{n:2d} "
        f"({stats['sr_pct']:5.1f}%) | "
        f"families={stats['tasks_solved']:2d}/{stats['tasks_total']:2d} | "
        f"wall={stats['mean_wall_s']:5.1f}s steps={stats['mean_steps']:4.1f} "
        f"rldx={stats['mean_rldx_calls']:4.1f} turns={stats['mean_turns']:4.1f} | "
        f"RR4B q={stats['rr_queries']} err={stats['rr_errors']} "
        f"lat={stats['rr_mean_latency_s']:.3f}s dyn={stats['rr_dynamic']} "
        f"anc={stats['rr_anchor']} anom={stats['rr_anomalies']}"
    )


def build_argparser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the paired evaluation audit script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help="Named arm specification LABEL=PATH_OR_GLOB (repeatable).",
    )
    parser.add_argument("--arm0", default=None, help="Path or glob for Arm 0 (off).")
    parser.add_argument("--arm1", default=None, help="Path or glob for Arm 1 (rgen).")
    parser.add_argument(
        "--arm2", default=None, help="Path or glob for Arm 2 (dynamic)."
    )
    parser.add_argument(
        "--details", action="store_true", help="Print per-case comparison."
    )
    parser.add_argument("--allow-zero-action", action="store_true", default=False)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for auditing and comparing StageRubricMonitor arms."""
    parser = build_argparser()
    args = parser.parse_args(argv)

    arm_specs: list[tuple[str, str]] = []
    if args.arm0:
        arm_specs.append(("Arm0(Base)", args.arm0))
    if args.arm1:
        arm_specs.append(("Arm1(Rgen)", args.arm1))
    if args.arm2:
        arm_specs.append(("Arm2(Dyn)", args.arm2))
    for item in args.arm:
        if "=" not in item:
            parser.error(f"--arm must use LABEL=PATH format, got: {item!r}")
        label, path_spec = item.split("=", 1)
        arm_specs.append((label.strip(), path_spec.strip()))

    if not arm_specs:
        parser.error(
            "Provide at least one arm via --arm LABEL=PATH or --arm0/--arm1/--arm2"
        )

    arms = {
        label: load_arm(spec, filter_zero_action=not args.allow_zero_action)
        for label, spec in arm_specs
    }

    report: dict[str, Any] = {"overall": {}, "paired": {}, "mcnemar": []}

    print("=== ARM SUMMARY (ALL VALID CASES) ===")
    for label, data in arms.items():
        stats = compute_arm_stats(data)
        report["overall"][label] = stats
        print_summary_row(label, stats)

    labels = list(arms.keys())
    if len(labels) >= 2:
        common = sorted(set.intersection(*(set(d.keys()) for d in arms.values())))
        print(f"\n=== PAIRED COMMON CASES (n={len(common)}) ===")
        if common:
            for label, data in arms.items():
                sub = {c: data[c] for c in common}
                stats = compute_arm_stats(sub)
                report["paired"][label] = stats
                print_summary_row(label, stats)

            print("\n=== PAIRED EXACT MCNEMAR TESTS ===")
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    la, lb = labels[i], labels[j]
                    da, db = arms[la], arms[lb]
                    a_only = sum(
                        bool(da[c]["success"]) and not bool(db[c]["success"])
                        for c in common
                    )
                    b_only = sum(
                        bool(db[c]["success"]) and not bool(da[c]["success"])
                        for c in common
                    )
                    p_val = exact_mcnemar_pvalue(a_only, b_only)
                    delta_pp = 100.0 * (b_only - a_only) / len(common)
                    row = {
                        "arm_a": la,
                        "arm_b": lb,
                        "n": len(common),
                        "a_only_wins": a_only,
                        "b_only_wins": b_only,
                        "delta_b_minus_a_pp": round(delta_pp, 2),
                        "p_mcnemar_exact": round(p_val, 6),
                    }
                    report["mcnemar"].append(row)
                    print(
                        f"{lb} vs {la}: delta={delta_pp:+5.1f} pp "
                        f"({lb}_only={b_only}, {la}_only={a_only}, "
                        f"exact McNemar p={p_val:.4f})"
                    )

            print("\n=== TASK-FAMILY BREAKDOWN (PAIRED) ===")
            tasks = sorted({arms[labels[0]][c]["task"] for c in common})
            header = f"{'TASK':26s} {'N':>2s} | " + " ".join(
                f"{lbl:>12s}" for lbl in labels
            )
            print(header)
            print("-" * len(header))
            for task in tasks:
                t_cases = [c for c in common if arms[labels[0]][c]["task"] == task]
                cols = []
                for lbl in labels:
                    wins = sum(bool(arms[lbl][c]["success"]) for c in t_cases)
                    pct = 100.0 * wins / len(t_cases)
                    cols.append(f"{wins:2d}/{len(t_cases):<2d} ({pct:4.0f}%)")
                print(
                    f"{task:26s} {len(t_cases):2d} | "
                    + " ".join(f"{col:>12s}" for col in cols)
                )

            if args.details:
                print("\n=== PER-CASE OUTCOMES (PAIRED) ===")
                hdr = f"{'CASE':7s} {'TASK':24s} | " + " ".join(
                    f"{lbl:>11s}" for lbl in labels
                )
                print(hdr)
                print("-" * len(hdr))
                for c in common:
                    task = arms[labels[0]][c]["task"]
                    marks = [
                        "WIN" if arms[lbl][c]["success"] else "fail" for lbl in labels
                    ]
                    print(
                        f"{c:7s} {task:24s} | "
                        + " ".join(f"{mark:>11s}" for mark in marks)
                    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
