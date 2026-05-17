"""Smoke test — Orchestrator runs end-to-end on a small MIPLIB instance.

Requires a working Gurobi license and the shipped MIPLIB catalog. Skipped
cleanly when either is missing so pure-CI environments still pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("gurobipy")

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "data" / "miplib_catalog.json"


@pytest.mark.gurobi
def test_orchestrator_tunes_markshare_4_0(tmp_path: Path) -> None:
    if not CATALOG_PATH.exists():
        pytest.skip(f"MIPLIB catalog not found at {CATALOG_PATH}")

    from optimaze.config import OptimazeConfig
    from optimaze.core.orchestrator import Orchestrator
    from optimaze.harness.miplib_loader import MIPLIBLoader

    loader = MIPLIBLoader(catalog_path=CATALOG_PATH)
    instance = loader.get("markshare_4_0")
    if instance is None:
        pytest.skip("markshare_4_0 not present in catalog")

    output_dir = tmp_path / "optimaze_out"
    cfg = OptimazeConfig(output_dir=output_dir, seed=42)
    orchestrator = Orchestrator(config=cfg, llm_client=None)

    result = orchestrator.tune(
        instance.mps_path,
        budget_seconds=30,
        max_trials=3,
        seed=42,
    )

    successful = [t for t in result.trials if t.error is None]
    assert len(successful) >= 1, "expected at least one trial to succeed"

    optimal = [t for t in successful if t.status == 2]
    assert len(optimal) >= 1, "expected at least one OPTIMAL (status=2) trial"

    report_path = output_dir / "tuning_report.md"
    assert report_path.exists(), "tuning_report.md was not written"
    assert report_path.stat().st_size > 0, "tuning_report.md is empty"

    best_config_path = output_dir / "best_config.json"
    assert best_config_path.exists(), "best_config.json was not written"
