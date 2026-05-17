"""Unit tests for EvalRunner."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from optimaze.agents.perf_differ import STATUS_OPTIMAL, STATUS_TIME_LIMIT
from optimaze.core.config_space import ConfigSpace
from optimaze.core.trial_store import TrialOutcome, TrialStore
from optimaze.harness.active_learner import ActiveLearner
from optimaze.harness.eval_runner import EvalRunner
from optimaze.trials.param_trial import TrialSpec


def _config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class _StubInstance:
    name: str
    mps_path: Path
    tier: str = "dev"
    file_size_bytes: int = 1024
    tags: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class _StubLoader:
    def __init__(self, instances: list[_StubInstance]) -> None:
        self._instances = instances

    def iter(self, tier: str | None = None) -> Iterator[_StubInstance]:
        for inst in self._instances:
            if tier is None or inst.tier == tier:
                yield inst

    def get(self, name: str) -> _StubInstance | None:
        for inst in self._instances:
            if inst.name == name:
                return inst
        return None


class _FakePool:
    """Pool stand-in that synthesizes TrialOutcomes from a callback."""

    def __init__(self, runner) -> None:  # noqa: ANN001
        self._runner = runner
        self.submitted: list[TrialSpec] = []

    def submit_many(self, specs: list[TrialSpec]) -> list[Future]:
        futures: list[Future] = []
        for spec in specs:
            self.submitted.append(spec)
            fut: Future = Future()
            fut.set_result(self._runner(spec))
            futures.append(fut)
        return futures

    def shutdown(self, wait: bool = True) -> None:
        return None


def _outcome_for(
    spec: TrialSpec,
    *,
    solve_time_s: float = 1.0,
    status: int = STATUS_OPTIMAL,
    hit_time_limit: bool = False,
    gap: float | None = 0.0,
    error: str | None = None,
) -> TrialOutcome:
    return TrialOutcome(
        trial_id=spec.trial_id,
        instance_id=spec.instance_id,
        config=dict(spec.config),
        config_hash=_config_hash(spec.config),
        solve_time_s=solve_time_s,
        objective=42.0,
        gap=gap,
        bb_nodes=100,
        status=status,
        hit_time_limit=hit_time_limit,
        error=error,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=solve_time_s + 0.05,
        log_path=None,
        rationale=spec.rationale,
    )


def _make_runner(
    instances: list[_StubInstance],
    *,
    fake_pool: _FakePool,
    n_initial: int = 2,
    n_total: int = 3,
    trial_store: TrialStore | None = None,
) -> EvalRunner:
    space = ConfigSpace()
    learner = ActiveLearner(
        space,
        n_initial_per_instance=n_initial,
        n_total_per_instance=n_total,
        rng=np.random.default_rng(0),
    )
    runner = EvalRunner(
        loader=_StubLoader(instances),  # type: ignore[arg-type]
        config_space=space,
        active_learner=learner,
        trial_store=trial_store if trial_store is not None else TrialStore(),
        pool_workers=1,
    )
    runner._make_pool = lambda: fake_pool  # type: ignore[method-assign]
    runner._shutdown_pool = lambda: None  # type: ignore[method-assign]
    return runner


def test_run_tier_empty_returns_empty_report() -> None:
    fake_pool = _FakePool(lambda spec: _outcome_for(spec))
    runner = _make_runner([], fake_pool=fake_pool)
    report = runner.run_tier("dev")
    assert report.n_instances == 0
    assert report.n_trials == 0
    assert report.median_speedup == 1.0
    assert report.pct_improved == 0.0
    assert report.pct_optimal == 0.0
    assert report.per_instance == {}


def test_baselines_always_run_first_per_instance() -> None:
    instances = [
        _StubInstance(name="a", mps_path=Path("/tmp/a.mps")),
        _StubInstance(name="b", mps_path=Path("/tmp/b.mps")),
    ]
    submitted_order: list[tuple[str, str]] = []
    space = ConfigSpace()
    default_hash = _config_hash(space.default())

    def runner_cb(spec: TrialSpec) -> TrialOutcome:
        submitted_order.append((spec.instance_id, _config_hash(spec.config)))
        return _outcome_for(spec)

    fake_pool = _FakePool(runner_cb)
    runner = _make_runner(instances, fake_pool=fake_pool, n_initial=2, n_total=2)
    runner.run_tier("dev")

    # First 2 trials submitted must be baselines.
    assert len(submitted_order) >= 2
    first_two_hashes = [h for _, h in submitted_order[:2]]
    assert all(h == default_hash for h in first_two_hashes)


def test_resume_skips_already_run_trials() -> None:
    instances = [_StubInstance(name="a", mps_path=Path("/tmp/a.mps"))]
    space = ConfigSpace()
    default_cfg = space.default()
    store = TrialStore()
    pre_existing = _outcome_for(
        TrialSpec(
            instance_id="a",
            model_path=Path("/tmp/a.mps"),
            config=default_cfg,
        ),
        solve_time_s=2.0,
    )
    store.record(pre_existing)

    submitted: list[str] = []
    fake_pool = _FakePool(
        lambda spec: (submitted.append(_config_hash(spec.config)) or _outcome_for(spec))
    )
    runner = _make_runner(
        instances,
        fake_pool=fake_pool,
        trial_store=store,
        n_initial=2,
        n_total=2,
    )
    runner.run_tier("dev", resume=True)

    default_hash = _config_hash(default_cfg)
    assert default_hash not in submitted


def test_summarize_computes_metrics() -> None:
    instances = [
        _StubInstance(name="a", mps_path=Path("/tmp/a.mps")),
        _StubInstance(name="b", mps_path=Path("/tmp/b.mps")),
        _StubInstance(name="c", mps_path=Path("/tmp/c.mps")),
    ]
    space = ConfigSpace()
    fake_pool = _FakePool(lambda spec: _outcome_for(spec))
    runner = _make_runner(instances, fake_pool=fake_pool)

    default_cfg = space.default()
    rng = np.random.default_rng(0)
    other_cfg = space.nearby(default_cfg, rng)

    def baseline(name: str, t: float) -> TrialOutcome:
        return _outcome_for(
            TrialSpec(
                instance_id=name, model_path=Path(f"/tmp/{name}.mps"), config=default_cfg
            ),
            solve_time_s=t,
        )

    def trial(name: str, t: float, cfg: dict = None) -> TrialOutcome:  # type: ignore[assignment]
        return _outcome_for(
            TrialSpec(
                instance_id=name,
                model_path=Path(f"/tmp/{name}.mps"),
                config=cfg if cfg is not None else other_cfg,
            ),
            solve_time_s=t,
        )

    # a: 2x speedup; b: no improvement; c: 5x improvement
    outcomes = [
        baseline("a", 10.0),
        trial("a", 5.0),
        baseline("b", 4.0),
        trial("b", 4.0),
        baseline("c", 10.0),
        trial("c", 2.0),
    ]
    report = runner.summarize(outcomes)
    assert report.n_instances == 3
    assert report.n_trials == 6
    # Median speedups of [2.0, 1.0, 5.0] → 2.0
    assert report.median_speedup == pytest.approx(2.0)
    # 2 of 3 instances improved by ≥10%
    assert report.pct_improved == pytest.approx(2 / 3)
    # All 3 best trials hit OPTIMAL
    assert report.pct_optimal == pytest.approx(1.0)


def test_summarize_caps_speedup_at_10x() -> None:
    instances = [_StubInstance(name="a", mps_path=Path("/tmp/a.mps"))]
    space = ConfigSpace()
    fake_pool = _FakePool(lambda spec: _outcome_for(spec))
    runner = _make_runner(instances, fake_pool=fake_pool)

    default_cfg = space.default()
    rng = np.random.default_rng(0)
    other_cfg = space.nearby(default_cfg, rng)

    outcomes = [
        _outcome_for(
            TrialSpec(instance_id="a", model_path=Path("/tmp/a.mps"), config=default_cfg),
            solve_time_s=1000.0,
            hit_time_limit=True,
            status=STATUS_TIME_LIMIT,
            gap=0.5,
        ),
        _outcome_for(
            TrialSpec(instance_id="a", model_path=Path("/tmp/a.mps"), config=other_cfg),
            solve_time_s=2.0,
            status=STATUS_OPTIMAL,
        ),
    ]
    report = runner.summarize(outcomes)
    assert report.per_instance["a"]["best_speedup"] == pytest.approx(10.0)


def test_run_tier_uses_existing_baseline() -> None:
    instances = [_StubInstance(name="a", mps_path=Path("/tmp/a.mps"))]
    space = ConfigSpace()
    default_cfg = space.default()

    store = TrialStore()
    store.record(
        _outcome_for(
            TrialSpec(instance_id="a", model_path=Path("/tmp/a.mps"), config=default_cfg),
            solve_time_s=10.0,
        )
    )

    fake_pool = _FakePool(lambda spec: _outcome_for(spec, solve_time_s=2.0))
    runner = _make_runner(
        instances,
        fake_pool=fake_pool,
        trial_store=store,
        n_initial=2,
        n_total=2,
    )
    report = runner.run_tier("dev", resume=True)

    # 1 pre-existing baseline + at least 1 new trial.
    assert report.n_trials >= 2
    # Best should be a 5x speedup (10s baseline / 2s trial).
    assert report.per_instance["a"]["best_speedup"] == pytest.approx(5.0)
