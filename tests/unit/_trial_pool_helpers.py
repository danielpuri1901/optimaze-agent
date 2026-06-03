"""Picklable helpers for trial_pool tests (spawn workers need top-level imports)."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any

from optimaze.core.trial_store import TrialOutcome
from optimaze.trials.param_trial import TrialSpec, _config_hash


def _outcome(spec: TrialSpec, **overrides: Any) -> TrialOutcome:
    base = TrialOutcome(
        trial_id=spec.trial_id,
        instance_id=spec.instance_id,
        config=dict(spec.config),
        config_hash=_config_hash(spec.config),
        solve_time_s=0.01,
        objective=1.0,
        gap=0.0,
        bb_nodes=1,
        status=2,
        hit_time_limit=False,
        error=None,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=0.01,
        log_path=None,
        rationale=None,
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


def echo_runner(spec: TrialSpec, env: Any) -> TrialOutcome:  # noqa: ARG001
    return _outcome(spec, objective=float(spec.config.get("Method", 0)))


def echo_factory() -> Any:
    return echo_runner


def crash_runner(spec: TrialSpec, env: Any) -> TrialOutcome:  # noqa: ARG001
    if spec.config.get("crash"):
        os._exit(7)
    return _outcome(spec)


def crash_factory() -> Any:
    return crash_runner


def slow_runner(spec: TrialSpec, env: Any) -> TrialOutcome:  # noqa: ARG001
    if spec.config.get("hang"):
        time.sleep(10.0)
    return _outcome(spec)


def slow_factory() -> Any:
    return slow_runner


def blocker_runner(spec: TrialSpec, env: Any) -> TrialOutcome:  # noqa: ARG001
    sleep_s = spec.config.get("sleep_s")
    if sleep_s:
        time.sleep(float(sleep_s))
    return _outcome(spec, objective=float(spec.config.get("Method", 0)))


def blocker_factory() -> Any:
    return blocker_runner
