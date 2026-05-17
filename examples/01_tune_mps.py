"""Example 01 — Tune a MIPLIB instance with no LLM.

Loads a MIPLIB instance via ``MIPLIBLoader``, runs the Orchestrator in
pure-bandit mode (no LLM, no API key, no model download), and prints the
result. Self-contained: works on any machine with a Gurobi license and the
shipped ``data/miplib_catalog.json``.

Run from the repo root:

    python examples/01_tune_mps.py
"""

from __future__ import annotations

from pathlib import Path

from optimaze.config import OptimazeConfig
from optimaze.core.orchestrator import Orchestrator
from optimaze.harness.miplib_loader import MIPLIBLoader


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    catalog = repo_root / "data" / "miplib_catalog.json"

    loader = MIPLIBLoader(catalog_path=catalog)
    instance = loader.get("markshare_4_0")
    if instance is None:
        raise SystemExit("markshare_4_0 not found in catalog; check data/miplib_catalog.json")

    cfg = OptimazeConfig(output_dir=repo_root / "optimaze_out")
    orchestrator = Orchestrator(config=cfg, llm_client=None)  # llm_client=None disables LLM

    result = orchestrator.tune(
        instance.mps_path,
        budget_seconds=60,
        max_trials=5,
        seed=42,
    )

    print(f"instance:        {instance.name}")
    print(f"trials:          {len(result.trials)}")
    if result.baseline_outcome is not None:
        print(f"baseline:        {result.baseline_outcome.solve_time_s:.3f}s")
    print(f"best solve_time: {result.best_outcome.solve_time_s:.3f}s")
    print(f"improvement:     {result.improvement_pct:.2f}%")
    print(f"stopped reason:  {result.stopped_reason}")


if __name__ == "__main__":
    main()
