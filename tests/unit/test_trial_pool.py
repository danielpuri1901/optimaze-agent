"""Unit tests for TrialPool (uses fake trial runners so no Gurobi needed)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from optimaze.trials.param_trial import TrialSpec
from optimaze.trials.trial_pool import TrialPool

from . import _trial_pool_helpers as helpers


def _spec(tmp_path: Path, **cfg: Any) -> TrialSpec:
    model_path = tmp_path / "toy.mps"
    if not model_path.exists():
        model_path.write_text("dummy")
    return TrialSpec(
        instance_id="toy",
        model_path=model_path,
        config={"Method": 2, **cfg},
        timeout_s=5.0,
    )


def test_start_and_shutdown_no_zombies(tmp_path: Path) -> None:
    pool = TrialPool(n_workers=2, warmup=False, runner_factory=helpers.echo_factory)
    try:
        assert all(p.is_alive() for p in pool._workers)
    finally:
        pool.shutdown()
    time.sleep(0.2)
    assert all(not p.is_alive() for p in pool._workers)


def test_submit_resolves_future(tmp_path: Path) -> None:
    with TrialPool(n_workers=2, warmup=False, runner_factory=helpers.echo_factory) as pool:
        fut = pool.submit(_spec(tmp_path))
        outcome = fut.result(timeout=15.0)
        assert outcome.status == 2
        assert outcome.error is None
        assert outcome.objective == pytest.approx(2.0)


def test_submit_many_all_resolve(tmp_path: Path) -> None:
    with TrialPool(n_workers=3, warmup=False, runner_factory=helpers.echo_factory) as pool:
        specs = [_spec(tmp_path, Method=i % 5) for i in range(10)]
        futures = pool.submit_many(specs)
        assert len(futures) == 10
        outcomes = [f.result(timeout=20.0) for f in futures]
        assert len(outcomes) == 10
        assert all(o.status == 2 for o in outcomes)
        assert {int(o.objective) for o in outcomes} == {0, 1, 2, 3, 4}


def test_worker_crash_yields_failed_outcome_and_replaces(tmp_path: Path) -> None:
    with TrialPool(n_workers=1, warmup=False, runner_factory=helpers.crash_factory) as pool:
        original_pid = pool._workers[0].pid

        crash_fut = pool.submit(_spec(tmp_path, crash=1))
        outcome = crash_fut.result(timeout=15.0)
        assert outcome.status == -1
        assert outcome.error is not None
        assert "crashed" in outcome.error or "worker" in outcome.error

        # Watchdog should have replaced the worker; allow a moment.
        for _ in range(40):
            if pool._workers[0].is_alive() and pool._workers[0].pid != original_pid:
                break
            time.sleep(0.1)
        assert pool._workers[0].is_alive()
        assert pool._workers[0].pid != original_pid

        ok_fut = pool.submit(_spec(tmp_path))
        ok = ok_fut.result(timeout=15.0)
        assert ok.status == 2


def test_watchdog_timeout_kills_hung_worker(tmp_path: Path) -> None:
    pool = TrialPool(
        n_workers=1,
        warmup=False,
        runner_factory=helpers.slow_factory,
        watchdog_grace_s=0.5,
    )
    try:
        spec = _spec(tmp_path, hang=1)
        spec.timeout_s = 0.5
        fut = pool.submit(spec)
        outcome = fut.result(timeout=15.0)
        assert outcome.status == -1
        assert outcome.error is not None
        assert "timeout" in outcome.error or "crashed" in outcome.error
    finally:
        pool.shutdown()


def test_queued_job_not_killed_while_waiting(tmp_path: Path) -> None:
    # A fast job queued behind a slow one must NOT be killed as "worker timeout"
    # merely for waiting in the queue. Its timeout clock must start when it runs,
    # not when it was submitted.
    pool = TrialPool(
        n_workers=1, warmup=False, runner_factory=helpers.blocker_factory, watchdog_grace_s=0.3
    )
    try:
        slow = _spec(tmp_path, sleep_s=2.0)
        slow.timeout_s = 5.0  # start-based deadline (~5.3s) > 2s sleep -> not killed
        fast = _spec(tmp_path, Method=3)
        fast.timeout_s = 0.3  # submit-time deadline (~0.6s) would expire while it waits
        f_slow = pool.submit(slow)
        f_fast = pool.submit(fast)  # queued behind slow on the single worker
        out_fast = f_fast.result(timeout=20.0)
        out_slow = f_slow.result(timeout=20.0)
        assert out_fast.error is None, out_fast.error
        assert out_fast.status == 2
        assert int(out_fast.objective) == 3
        assert out_slow.status == 2
    finally:
        pool.shutdown()


def test_queued_job_survives_kill_of_job_ahead(tmp_path: Path) -> None:
    # If the job AHEAD overruns and its worker is killed by the watchdog, the
    # queued job behind it must not be lost — it must still run to completion.
    pool = TrialPool(
        n_workers=1, warmup=False, runner_factory=helpers.blocker_factory, watchdog_grace_s=0.3
    )
    try:
        hog = _spec(tmp_path, sleep_s=5.0)
        hog.timeout_s = 0.3  # start-based deadline (~0.6s) << 5s sleep -> watchdog kills it
        nxt = _spec(tmp_path, Method=4)
        nxt.timeout_s = 10.0
        f_hog = pool.submit(hog)
        f_next = pool.submit(nxt)  # queued behind the hog
        out_next = f_next.result(timeout=20.0)
        assert out_next.error is None, out_next.error
        assert out_next.status == 2
        assert int(out_next.objective) == 4
    finally:
        pool.shutdown()


def test_invalid_n_workers_raises() -> None:
    with pytest.raises(ValueError):
        TrialPool(n_workers=0, warmup=False, runner_factory=helpers.echo_factory)
