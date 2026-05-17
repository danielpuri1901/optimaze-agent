"""Example 03 — Tune with the Anthropic LLM backend.

Same shape as ``01_tune_mps.py`` but routes the proposer through the
Anthropic API instead of running pure-bandit. The LLM proposer adds
"creative" out-of-distribution arms (with decaying exploration probability)
on top of the Thompson sampling bandit; the bandit then evaluates them like
any other arm. In v0.4.0 the Anthropic / OpenAI backends use a hard-prompt
template (no soft prefix), so they work without a GPU.

Requires:
    pip install 'optimaze[hosted-llm]'
    export ANTHROPIC_API_KEY=sk-ant-...

Run from the repo root:

    python examples/03_with_anthropic_llm.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from optimaze.agents.llm_client import LLMError, build_client
from optimaze.config import OptimazeConfig
from optimaze.core.orchestrator import Orchestrator
from optimaze.harness.miplib_loader import MIPLIBLoader


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY is not set. Export it before running this example:\n"
            "    export ANTHROPIC_API_KEY=sk-ant-...\n"
            "Or run examples/01_tune_mps.py for a no-API-key version.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    try:
        llm_client = build_client("anthropic")
    except LLMError as exc:
        print(f"failed to build Anthropic client: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    repo_root = Path(__file__).resolve().parent.parent
    catalog = repo_root / "data" / "miplib_catalog.json"
    loader = MIPLIBLoader(catalog_path=catalog)
    instance = loader.get("markshare_4_0")
    if instance is None:
        raise SystemExit("markshare_4_0 not found in catalog")

    cfg = OptimazeConfig(
        llm_backend="anthropic",
        output_dir=repo_root / "optimaze_out_anthropic",
    )
    orchestrator = Orchestrator(config=cfg, llm_client=llm_client)

    result = orchestrator.tune(
        instance.mps_path,
        budget_seconds=120,
        max_trials=10,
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
