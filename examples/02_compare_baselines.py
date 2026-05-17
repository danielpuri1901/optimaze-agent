"""Example 02 — Compare Gurobi default vs a hand-picked tuned config on dev-tier instances.

Shows the lower-level API: ``TrialPool`` + ``ConfigSpace`` + ``TrialSpec``,
without the Orchestrator's bandit loop. Runs three MIPLIB dev-tier instances
with the Gurobi default and then with the config that won on
``markshare_4_0`` in our smoke test, and prints a side-by-side comparison
table.

The "tuned" config used here is reproduced verbatim from
``optimaze_out/best_config.json`` from the v0.4.0 smoke run. It is NOT
guaranteed to beat default on every instance — that is precisely why the
real product uses a bandit loop with per-instance retrieval.

Run from the repo root:

    python examples/02_compare_baselines.py
"""

from __future__ import annotations

from pathlib import Path

from optimaze.core.config_space import ConfigSpace
from optimaze.harness.miplib_loader import MIPLIBLoader
from optimaze.trials.param_trial import TrialSpec
from optimaze.trials.trial_pool import TrialPool

# Three small dev-tier instances we know finish quickly.
INSTANCES = ["markshare_4_0", "enlight_hard", "sp150x300d"]

# Reproduced from optimaze_out/best_config.json (markshare_4_0 winner).
TUNED_CONFIG: dict[str, float | int] = {
    "Method": 3,
    "MIPFocus": 1,
    "Cuts": -1,
    "Heuristics": 0.6438651200806645,
    "Presolve": 2,
    "Symmetry": 0,
    "VarBranch": 3,
    "BranchDir": 0,
    "NodeMethod": 1,
}


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    catalog = repo_root / "data" / "miplib_catalog.json"
    loader = MIPLIBLoader(catalog_path=catalog)
    space = ConfigSpace()
    default_config = space.default()

    pool = TrialPool(n_workers=2)
    try:
        rows: list[tuple[str, float, float]] = []
        for name in INSTANCES:
            instance = loader.get(name)
            if instance is None:
                print(f"skipping {name}: not in catalog")
                continue

            baseline_spec = TrialSpec(
                instance_id=name,
                model_path=instance.mps_path,
                config=dict(default_config),
                timeout_s=60.0,
                seed=42,
                rationale="default",
            )
            tuned_spec = TrialSpec(
                instance_id=name,
                model_path=instance.mps_path,
                config=dict(TUNED_CONFIG),
                timeout_s=60.0,
                seed=42,
                rationale="markshare_4_0 winner",
            )

            baseline = pool.submit(baseline_spec).result()
            tuned = pool.submit(tuned_spec).result()
            rows.append((name, baseline.solve_time_s, tuned.solve_time_s))
    finally:
        pool.shutdown(wait=True)

    print()
    print(f"{'instance':<22}{'default (s)':>14}{'tuned (s)':>14}{'speedup':>12}")
    print("-" * 62)
    for name, base, tuned in rows:
        speedup = (base / tuned) if tuned > 0 else float("inf")
        print(f"{name:<22}{base:>14.3f}{tuned:>14.3f}{speedup:>11.2f}x")


if __name__ == "__main__":
    main()
