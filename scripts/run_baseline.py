#!/usr/bin/env python3
"""Run Gurobi baseline solves on a catalog tier.

Reads data/miplib_catalog.json, filters to a tier, solves each instance with
default parameters and a 2-minute time limit, and writes per-instance results
to a JSON file. Per-instance Gurobi logs go to data/logs/baseline_<name>.log.

Usage:
    python run_baseline.py --tier dev --output data/baselines_dev.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

REPO = Path(__file__).resolve().parent.parent
CATALOG = REPO / "data" / "miplib_catalog.json"
LOG_DIR = REPO / "data" / "logs"

DEFAULT_TIME_LIMIT_S = 120


def solve_one(entry: dict, time_limit_s: int) -> dict:
    name = entry["name"]
    mps_path = entry["mps_path"]
    log_path = LOG_DIR / f"baseline_{name}.log"
    result: dict = {
        "name": name,
        "solve_time_s": None,
        "objective": None,
        "gap": None,
        "bb_nodes": None,
        "status": None,
        "hit_time_limit": False,
        "error": None,
    }
    try:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 1)
        env.setParam("LogToConsole", 0)
        env.setParam("LogFile", str(log_path))
        env.start()
        model = gp.read(mps_path, env=env)
        model.setParam("TimeLimit", time_limit_s)
        t0 = time.perf_counter()
        model.optimize()
        elapsed = time.perf_counter() - t0

        result["solve_time_s"] = elapsed
        result["status"] = int(model.Status)
        result["hit_time_limit"] = model.Status == GRB.TIME_LIMIT
        try:
            result["bb_nodes"] = float(model.NodeCount)
        except (AttributeError, gp.GurobiError):
            result["bb_nodes"] = None
        try:
            result["objective"] = float(model.ObjVal)
        except (AttributeError, gp.GurobiError):
            result["objective"] = None
        try:
            result["gap"] = float(model.MIPGap)
        except (AttributeError, gp.GurobiError):
            result["gap"] = None

        model.dispose()
        env.dispose()
    except gp.GurobiError as e:
        result["error"] = f"GurobiError: {e}"
    except Exception as e:  # noqa: BLE001 - we want to capture any failure per instance
        result["error"] = f"{type(e).__name__}: {e}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", required=True, choices=["dev", "ci", "benchmark"])
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument(
        "--time-limit", type=int, default=DEFAULT_TIME_LIMIT_S, help="Per-instance time limit (s)"
    )
    parser.add_argument("--catalog", default=str(CATALOG))
    args = parser.parse_args()

    catalog_path = Path(args.catalog)
    entries = json.loads(catalog_path.read_text())
    tier_entries = [e for e in entries if e.get("tier") == args.tier]
    print(f"Solving {len(tier_entries)} instances in tier '{args.tier}' (time limit {args.time_limit}s)")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for i, entry in enumerate(tier_entries, 1):
        print(f"[{i}/{len(tier_entries)}] {entry['name']} ({entry['file_size_bytes'] / 1e6:.2f} MB)")
        r = solve_one(entry, args.time_limit)
        bb = r["bb_nodes"]
        bb_s = f"{int(bb)}" if bb is not None else "n/a"
        print(
            f"    status={r['status']} time={r['solve_time_s']}s obj={r['objective']} "
            f"gap={r['gap']} nodes={bb_s} timed_out={r['hit_time_limit']} err={r['error']}"
        )
        results.append(r)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
