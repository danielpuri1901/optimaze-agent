"""Unit tests for the formulation trial runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from optimaze.formulation.rewriter import RewriteSuggestion
from optimaze.formulation.safe_eval import SafeEvalResult
from optimaze.trials.formulation_trial import (
    FormulationTrialSpec,
    _inject_param_config,
    run_formulation_trial,
)

SOURCE = (
    "import gurobipy as gp\n"
    "from gurobipy import GRB\n"
    "import math\n"
    "\n"
    "m = gp.Model()\n"
    "x = m.addVar(lb=0, ub=10)\n"
    "m.setObjective(x, GRB.MAXIMIZE)\n"
    "m.optimize()\n"
)


def _spec(tmp_path: Path, **overrides: Any) -> FormulationTrialSpec:
    kwargs: dict[str, Any] = {
        "instance_id": "toy",
        "original_source_path": tmp_path / "toy.py",
        "rewritten_source": SOURCE,
        "param_config": {"Method": 2, "Heuristics": 0.25},
        "timeout_s": 30.0,
        "seed": 7,
    }
    kwargs.update(overrides)
    return FormulationTrialSpec(**kwargs)


def test_inject_param_config_lands_after_imports() -> None:
    injected = _inject_param_config(SOURCE, {"Method": 2}, timeout_s=30.0, seed=7)
    lines = injected.splitlines()
    math_idx = next(i for i, ln in enumerate(lines) if ln == "import math")
    model_idx = next(i for i, ln in enumerate(lines) if ln.startswith("m = gp.Model"))
    block_idx = next(i for i, ln in enumerate(lines) if "optimaze param injection" in ln)
    assert math_idx < block_idx < model_idx
    assert "Method" in injected
    assert "TimeLimit" in injected
    assert "Seed" in injected


def test_run_formulation_trial_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_for_metrics(source: str, timeout_s: float = 120.0, workdir: Any = None) -> SafeEvalResult:
        captured["source"] = source
        captured["timeout_s"] = timeout_s
        return SafeEvalResult(
            success=True,
            error=None,
            runtime_s=1.23,
            model_loaded=True,
            objective=99.0,
            log_output="ok",
            gap=0.01,
            nodes=42,
            status=2,
        )

    monkeypatch.setattr(
        "optimaze.trials.formulation_trial.safe_eval.run_for_metrics",
        fake_run_for_metrics,
    )

    spec = _spec(
        tmp_path,
        rewrite_suggestion=RewriteSuggestion(
            rewrite_type="aggregate_constraints",
            description="merge dominated row",
            target_lines=[6],
            confidence=0.7,
        ),
    )
    outcome = run_formulation_trial(spec)

    assert outcome.status == 2
    assert outcome.objective == 99.0
    assert outcome.gap == 0.01
    assert outcome.bb_nodes == 42
    assert outcome.solve_time_s == pytest.approx(1.23)
    assert outcome.error is None
    assert outcome.instance_id == "toy"
    assert outcome.config == {"Method": 2, "Heuristics": 0.25}
    assert outcome.rationale is not None
    assert "aggregate_constraints" in outcome.rationale
    assert "optimaze param injection" in captured["source"]
    assert captured["timeout_s"] == 30.0


def test_run_formulation_trial_safe_eval_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run_for_metrics(source: str, timeout_s: float = 120.0, workdir: Any = None) -> SafeEvalResult:
        return SafeEvalResult(
            success=False,
            error="timeout after 30.0s",
            runtime_s=30.0,
            model_loaded=False,
            objective=None,
            log_output="",
        )

    monkeypatch.setattr(
        "optimaze.trials.formulation_trial.safe_eval.run_for_metrics",
        fake_run_for_metrics,
    )

    spec = _spec(tmp_path)
    outcome = run_formulation_trial(spec)
    assert outcome.status == -1
    assert outcome.error == "timeout after 30.0s"
    assert outcome.objective is None
    assert outcome.gap is None
    assert outcome.bb_nodes is None


def test_run_formulation_trial_without_suggestion_has_no_rationale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "optimaze.trials.formulation_trial.safe_eval.run_for_metrics",
        lambda *a, **kw: SafeEvalResult(
            success=True, error=None, runtime_s=0.1, model_loaded=True,
            objective=1.0, log_output="", status=2,
        ),
    )
    outcome = run_formulation_trial(_spec(tmp_path))
    assert outcome.rationale is None
