"""Unit tests for ``optimaze.core.orchestrator``.

Heavily mocked: no Gurobi, no LLM, no real TrialPool spin-up.
"""

from __future__ import annotations

import json
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from optimaze.agents.proposer import Proposal, ProposerState
from optimaze.config import OptimazeConfig
from optimaze.core.orchestrator import Orchestrator
from optimaze.core.trial_store import TrialOutcome, TrialStore

# --- fakes -----------------------------------------------------------------


def _make_outcome(
    idx: int,
    *,
    solve_time: float = 1.0,
    status: int = 2,
    error: str | None = None,
    config: dict[str, Any] | None = None,
    rationale: str = "",
) -> TrialOutcome:
    return TrialOutcome(
        trial_id=f"t{idx}",
        instance_id="toy",
        config=dict(config or {"Method": idx}),
        config_hash=f"h{idx}",
        solve_time_s=solve_time,
        objective=1.0,
        gap=0.0,
        bb_nodes=1,
        status=status,
        hit_time_limit=False,
        error=error,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=solve_time,
        log_path=None,
        rationale=rationale,
    )


class _FakePool:
    """Stand-in for TrialPool that immediately resolves futures."""

    def __init__(self, n_workers: int = 1, outcomes: list[TrialOutcome] | None = None) -> None:
        self.n_workers = n_workers
        self._outcomes = list(outcomes or [])
        self._counter = 0
        self.submitted: list[Any] = []
        self.shutdown_called = False

    def submit(self, spec: Any) -> Future:
        self.submitted.append(spec)
        fut: Future = Future()
        if self._outcomes:
            outcome = self._outcomes[min(self._counter, len(self._outcomes) - 1)]
        else:
            outcome = _make_outcome(self._counter)
        self._counter += 1
        # Replace trial_id/instance_id from spec so trial_store keys line up.
        outcome.trial_id = spec.trial_id
        outcome.instance_id = spec.instance_id
        outcome.config = dict(spec.config)
        fut.set_result(outcome)
        return fut

    def shutdown(self, wait: bool = True) -> None:
        self.shutdown_called = True


class _FakeProposer:
    """Cycles through a scripted list of proposals."""

    def __init__(self, proposals: list[Proposal]) -> None:
        self._proposals = list(proposals)
        self._i = 0
        self.updates: list[tuple[str, float]] = []
        self.config_space = None

    def initialize_state(
        self,
        instance_id: str,
        instance_features: dict[str, Any],
        similar_instances: list[Any],
        prior_configs: list[dict[str, Any]],
    ) -> ProposerState:
        return ProposerState(
            arms={},
            trials_so_far=0,
            instance_features=dict(instance_features),
            instance_id=instance_id,
            similar_instances=list(similar_instances),
        )

    def propose(self, state: ProposerState) -> Proposal:
        p = self._proposals[min(self._i, len(self._proposals) - 1)]
        self._i += 1
        state.trials_so_far += 0  # advanced by update()
        return p

    def update(self, state: ProposerState, arm_id: str, reward: float) -> None:
        self.updates.append((arm_id, reward))
        state.trials_so_far += 1


class _FakeEmbedder:
    DIM = 24

    def embed(self, features: Any) -> np.ndarray:
        return np.zeros(self.DIM, dtype=np.float32)


class _FakePerfDiffer:
    def compute_reward(self, outcome: TrialOutcome, baseline: TrialOutcome | None) -> float:
        if outcome.error is not None:
            return 0.0
        if baseline is None:
            return 0.2
        return min(1.0, baseline.solve_time_s / max(outcome.solve_time_s, 1e-9) / 5.0)

    def rank(self, trials: list[TrialOutcome], baseline: TrialOutcome | None = None) -> Any:
        ordered = sorted(
            [t for t in trials if t.error is None],
            key=lambda t: t.solve_time_s,
        )

        @dataclass
        class _Report:
            best: TrialOutcome
            ranking: list[Any]
            explanation: str
            improvement_pct: float
            baseline: TrialOutcome | None

        best = ordered[0]
        imp = 0.0
        if baseline is not None and baseline.solve_time_s > 0:
            imp = (baseline.solve_time_s - best.solve_time_s) / baseline.solve_time_s * 100.0
        return _Report(
            best=best,
            ranking=ordered,
            explanation="mocked rationale",
            improvement_pct=imp,
            baseline=baseline,
        )


def _make_orchestrator(
    tmp_path: Path,
    proposals: list[Proposal],
    outcomes: list[TrialOutcome],
    *,
    pool: _FakePool | None = None,
    no_improvement_count: int = 5,
) -> tuple[Orchestrator, _FakePool, _FakeProposer]:
    cfg = OptimazeConfig(
        output_dir=tmp_path / "out",
        convergence_no_improvement_count=no_improvement_count,
        trial_pool_workers=1,
    )
    proposer = _FakeProposer(proposals)
    pool = pool or _FakePool(outcomes=outcomes)
    orch = Orchestrator(
        config=cfg,
        llm_client=None,
        trial_store=TrialStore(),
        embedder=_FakeEmbedder(),
        proposer=proposer,  # type: ignore[arg-type]
        perf_differ=_FakePerfDiffer(),  # type: ignore[arg-type]
        trial_pool_factory=lambda n_workers: pool,
    )
    return orch, pool, proposer


# --- tests -----------------------------------------------------------------


def test_should_stop_budget_exhausted(tmp_path: Path) -> None:
    orch, _, _ = _make_orchestrator(tmp_path, [], [])
    stop, reason = orch._should_stop([], wall_elapsed_s=601.0, budget_s=600.0, max_trials=100)
    assert stop and reason == "budget"


def test_should_stop_max_trials(tmp_path: Path) -> None:
    orch, _, _ = _make_orchestrator(tmp_path, [], [])
    trials = [_make_outcome(i) for i in range(10)]
    stop, reason = orch._should_stop(trials, wall_elapsed_s=1.0, budget_s=600.0, max_trials=10)
    assert stop and reason == "max_trials"


def test_should_stop_no_improvement(tmp_path: Path) -> None:
    orch, _, _ = _make_orchestrator(tmp_path, [], [], no_improvement_count=3)
    # Best is trial 0 (fast); subsequent 3 are slower, so no_improvement should trigger.
    trials = [
        _make_outcome(0, solve_time=0.5),
        _make_outcome(1, solve_time=2.0),
        _make_outcome(2, solve_time=2.0),
        _make_outcome(3, solve_time=2.0),
    ]
    stop, reason = orch._should_stop(trials, wall_elapsed_s=1.0, budget_s=600.0, max_trials=100)
    assert stop and reason == "no_improvement"


def test_should_stop_improvement_resets(tmp_path: Path) -> None:
    orch, _, _ = _make_orchestrator(tmp_path, [], [], no_improvement_count=3)
    # Last trial improves on the best → don't stop.
    trials = [
        _make_outcome(0, solve_time=2.0),
        _make_outcome(1, solve_time=2.0),
        _make_outcome(2, solve_time=2.0),
        _make_outcome(3, solve_time=0.5),
    ]
    stop, _ = orch._should_stop(trials, wall_elapsed_s=1.0, budget_s=600.0, max_trials=100)
    assert not stop


def test_cold_start_empty_index_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    orch, _, _ = _make_orchestrator(tmp_path, [], [])
    neighbors, priors = orch._cold_start_priors("toy", np.zeros(24, dtype=np.float32))
    assert neighbors == []
    assert priors == []


def _patch_features(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub extract_features_from_mps so the orchestrator doesn't touch Gurobi."""

    @dataclass
    class _FeatStub:
        n_vars: int = 10
        n_constraints: int = 5

    monkeypatch.setattr(
        "optimaze.core.orchestrator.extract_features_from_mps",
        lambda _path: _FeatStub(),
    )


def test_tune_end_to_end_writes_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_features(monkeypatch)
    model_path = tmp_path / "toy.mps"
    model_path.write_text("dummy")

    proposals = [
        Proposal(config={"Method": -1}, rationale="default", arm_id="a_default", source="default"),
        Proposal(config={"Method": 1}, rationale="bandit", arm_id="a1", source="bandit_sample"),
        Proposal(config={"Method": 2}, rationale="bandit", arm_id="a2", source="bandit_sample"),
        Proposal(config={"Method": 3}, rationale="llm", arm_id="a3", source="llm"),
        Proposal(config={"Method": 4}, rationale="bandit", arm_id="a4", source="bandit_sample"),
    ]
    outcomes = [
        _make_outcome(0, solve_time=2.0, config={"Method": -1}),
        _make_outcome(1, solve_time=1.0, config={"Method": 1}),
        _make_outcome(2, solve_time=0.5, config={"Method": 2}),
        _make_outcome(3, solve_time=0.8, config={"Method": 3}),
        _make_outcome(4, solve_time=0.6, config={"Method": 4}),
    ]
    orch, pool, proposer = _make_orchestrator(
        tmp_path, proposals, outcomes, no_improvement_count=10
    )

    result = orch.tune(model_path, budget_seconds=60, max_trials=5, instance_id="toy")

    assert len(result.trials) == 5
    assert result.stopped_reason == "max_trials"
    assert result.baseline_outcome is not None
    assert result.baseline_outcome.solve_time_s == 2.0
    assert result.best_outcome.solve_time_s == 0.5
    assert result.improvement_pct > 0
    assert pool.shutdown_called

    out_dir = orch.config.output_dir
    assert (out_dir / "best_config.json").exists()
    assert (out_dir / "tuning_report.md").exists()
    assert (out_dir / "trials.jsonl").exists()

    payload = json.loads((out_dir / "best_config.json").read_text())
    assert payload["instance_id"] == "toy"
    assert payload["config"]["Method"] == 2

    lines = (out_dir / "trials.jsonl").read_text().strip().splitlines()
    assert len(lines) == 5
    assert json.loads(lines[0])["config"]["Method"] == -1


def test_tune_creates_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_features(monkeypatch)
    model_path = tmp_path / "toy.mps"
    model_path.write_text("dummy")
    out_dir = tmp_path / "nested" / "fresh_out"

    proposals = [
        Proposal(config={"Method": 0}, rationale="r", arm_id="a", source="default"),
    ]
    outcomes = [_make_outcome(0, solve_time=1.0)]
    cfg = OptimazeConfig(output_dir=out_dir, trial_pool_workers=1)
    pool = _FakePool(outcomes=outcomes)
    orch = Orchestrator(
        config=cfg,
        llm_client=None,
        trial_store=TrialStore(),
        embedder=_FakeEmbedder(),
        proposer=_FakeProposer(proposals),  # type: ignore[arg-type]
        perf_differ=_FakePerfDiffer(),  # type: ignore[arg-type]
        trial_pool_factory=lambda n_workers: pool,
    )

    assert not out_dir.exists()
    orch.tune(model_path, budget_seconds=60, max_trials=1, instance_id="toy")
    assert out_dir.exists()


def test_tune_keyboard_interrupt_saves_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_features(monkeypatch)
    model_path = tmp_path / "toy.mps"
    model_path.write_text("dummy")

    proposals = [
        Proposal(config={"Method": 0}, rationale="r", arm_id="a", source="default"),
        Proposal(config={"Method": 1}, rationale="r", arm_id="b", source="bandit_sample"),
    ]
    outcomes = [_make_outcome(0, solve_time=1.0), _make_outcome(1, solve_time=0.5)]

    class _InterruptingPool(_FakePool):
        def submit(self, spec: Any) -> Future:
            if self._counter == 1:
                raise KeyboardInterrupt
            return super().submit(spec)

    pool = _InterruptingPool(outcomes=outcomes)
    cfg = OptimazeConfig(output_dir=tmp_path / "out", trial_pool_workers=1)
    orch = Orchestrator(
        config=cfg,
        llm_client=None,
        trial_store=TrialStore(),
        embedder=_FakeEmbedder(),
        proposer=_FakeProposer(proposals),  # type: ignore[arg-type]
        perf_differ=_FakePerfDiffer(),  # type: ignore[arg-type]
        trial_pool_factory=lambda n_workers: pool,
    )

    with pytest.raises(KeyboardInterrupt):
        orch.tune(model_path, budget_seconds=60, max_trials=5, instance_id="toy")

    # Partial trials persisted before the interrupt propagates.
    trials_path = cfg.output_dir / "trials.jsonl"
    assert trials_path.exists()
    lines = trials_path.read_text().strip().splitlines()
    assert len(lines) == 1
