"""Unit tests for ActiveLearner."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from optimaze.agents.perf_differ import STATUS_OPTIMAL
from optimaze.core.config_space import ConfigSpace
from optimaze.core.trial_store import TrialOutcome
from optimaze.harness.active_learner import ActiveLearner, TrialSchedule


@dataclass
class _StubInstance:
    name: str
    mps_path: Path
    tier: str = "dev"
    file_size_bytes: int = 1024
    tags: list[str] | None = None
    metadata: dict | None = None

    def __post_init__(self) -> None:
        if self.tags is None:
            self.tags = []
        if self.metadata is None:
            self.metadata = {}


def _instances(n: int = 3) -> list[_StubInstance]:
    return [
        _StubInstance(name=f"inst_{i}", mps_path=Path(f"/tmp/inst_{i}.mps")) for i in range(n)
    ]


def _outcome(instance_id: str, config: dict, solve_time_s: float = 1.0) -> TrialOutcome:
    return TrialOutcome(
        trial_id=uuid.uuid4().hex,
        instance_id=instance_id,
        config=dict(config),
        config_hash=uuid.uuid4().hex[:16],
        solve_time_s=solve_time_s,
        objective=1.0,
        gap=0.0,
        bb_nodes=10,
        status=STATUS_OPTIMAL,
        hit_time_limit=False,
        error=None,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=solve_time_s + 0.1,
        log_path=None,
        rationale=None,
    )


def test_initial_schedule_returns_n_initial_per_instance() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(space, n_initial_per_instance=5, rng=np.random.default_rng(42))
    schedules = learner.initial_schedule(_instances(3))

    assert len(schedules) == 3
    for s in schedules:
        assert len(s.configs) == 5


def test_default_config_is_always_first() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(space, n_initial_per_instance=4, rng=np.random.default_rng(0))
    schedules = learner.initial_schedule(_instances(2))
    default = space.default()
    for s in schedules:
        assert s.configs[0] == default


def test_initial_configs_are_valid() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(space, n_initial_per_instance=8, rng=np.random.default_rng(7))
    schedules = learner.initial_schedule(_instances(2))
    for s in schedules:
        for cfg in s.configs:
            assert space.is_valid(cfg), f"invalid cfg: {cfg}"


def test_followup_empty_outcomes_proposes_remaining() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(
        space,
        n_initial_per_instance=3,
        n_total_per_instance=8,
        rng=np.random.default_rng(1),
    )
    schedules = learner.followup_schedule(_instances(2), existing_outcomes=[])
    for s in schedules:
        assert len(s.configs) == 8


def test_followup_full_outcomes_returns_empty() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(
        space,
        n_initial_per_instance=2,
        n_total_per_instance=3,
        rng=np.random.default_rng(2),
    )
    insts = _instances(2)
    outcomes = []
    for inst in insts:
        for _ in range(3):
            outcomes.append(_outcome(inst.name, space.sample(np.random.default_rng(0))))
    schedules = learner.followup_schedule(insts, outcomes)
    for s in schedules:
        assert s.configs == []


def test_followup_partial_outcomes_fills_remainder() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(
        space,
        n_initial_per_instance=2,
        n_total_per_instance=6,
        rng=np.random.default_rng(3),
    )
    insts = _instances(1)
    outcomes = [_outcome(insts[0].name, space.default(), solve_time_s=2.0)]
    schedules = learner.followup_schedule(insts, outcomes)
    assert len(schedules) == 1
    assert len(schedules[0].configs) == 5
    for cfg in schedules[0].configs:
        assert space.is_valid(cfg)


def test_expected_information_gain_higher_for_far_configs() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(space, rng=np.random.default_rng(11))
    inst = _instances(1)[0]
    default = space.default()
    outcomes = [_outcome(inst.name, default)]

    near = dict(default)
    far = space.sample(np.random.default_rng(99))
    # Construct a far config: push every int param to its high.
    for p in space:
        if p.kind == "int":
            far[p.name] = int(p.high)
        else:
            far[p.name] = float(p.high)

    gain_near = learner.expected_information_gain(inst, near, outcomes)
    gain_far = learner.expected_information_gain(inst, far, outcomes)
    assert gain_far > gain_near


def test_expected_information_gain_no_outcomes_is_positive() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(space, rng=np.random.default_rng(0))
    inst = _instances(1)[0]
    gain = learner.expected_information_gain(inst, space.default(), [])
    assert gain > 0


def test_reproducible_with_same_seed() -> None:
    space = ConfigSpace()
    insts = _instances(2)

    learner_a = ActiveLearner(space, rng=np.random.default_rng(123), n_initial_per_instance=5)
    learner_b = ActiveLearner(space, rng=np.random.default_rng(123), n_initial_per_instance=5)

    sched_a = learner_a.initial_schedule(insts)
    sched_b = learner_b.initial_schedule(insts)
    assert [s.configs for s in sched_a] == [s.configs for s in sched_b]


def test_invalid_strategy_raises() -> None:
    with pytest.raises(ValueError):
        ActiveLearner(ConfigSpace(), strategy="nope")


def test_invalid_n_total_raises() -> None:
    with pytest.raises(ValueError):
        ActiveLearner(ConfigSpace(), n_initial_per_instance=10, n_total_per_instance=3)


def test_trial_schedule_to_specs() -> None:
    space = ConfigSpace()
    schedule = TrialSchedule(
        instance_id="inst_0",
        mps_path=Path("/tmp/inst_0.mps"),
        configs=[space.default(), space.sample(np.random.default_rng(0))],
    )
    specs = schedule.to_trial_specs(timeout_s=30.0, log_dir=Path("/tmp/logs"))
    assert len(specs) == 2
    for spec in specs:
        assert spec.instance_id == "inst_0"
        assert spec.timeout_s == 30.0
        assert spec.log_path == Path("/tmp/logs/inst_0.log")


def test_random_strategy_returns_valid_configs() -> None:
    space = ConfigSpace()
    learner = ActiveLearner(
        space,
        strategy="random",
        n_initial_per_instance=4,
        rng=np.random.default_rng(5),
    )
    schedules = learner.initial_schedule(_instances(2))
    for s in schedules:
        for cfg in s.configs:
            assert space.is_valid(cfg)
