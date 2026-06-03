"""Pool of warm Gurobi worker subprocesses for parallel trial execution."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import queue as queue_mod
import signal
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from optimaze.core.trial_store import TrialOutcome
from optimaze.trials.param_trial import TrialSpec, run_param_trial

TrialRunner = Callable[[TrialSpec, Any], TrialOutcome]


@dataclass
class _Job:
    job_id: str
    spec: TrialSpec


@dataclass
class _Result:
    job_id: str
    outcome: TrialOutcome | None
    error: str | None = None


@dataclass
class _Started:
    """Emitted by a worker the moment it picks a job off its queue."""

    job_id: str


_SENTINEL = "__OPTIMAZE_STOP__"

# Cap how many times a never-started job is re-queued after its worker dies.
# Recovers genuinely-orphaned jobs while bounding a job that crashes the worker
# before its _Started signal is processed (which would otherwise re-queue forever).
_MAX_RESUBMITS = 3


def _default_trial_runner(spec: TrialSpec, env: Any) -> TrialOutcome:
    return run_param_trial(spec, env=env)


def _worker_loop(
    in_q: mp.queues.Queue,
    out_q: mp.queues.Queue,
    warmup: bool,
    runner_factory: Callable[[], TrialRunner] | None = None,
) -> None:
    """Worker process entrypoint.

    Imports gurobipy once, starts an Env, then loops over jobs. A `runner_factory`
    can be passed at construction so tests substitute the trial implementation
    without needing a real Gurobi license. Factories must be picklable
    (importable top-level functions).
    """
    env: Any = None
    if warmup:
        try:
            import gurobipy as gp

            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.start()
        except Exception:
            env = None

    runner: TrialRunner = runner_factory() if runner_factory is not None else _default_trial_runner

    try:
        while True:
            try:
                item = in_q.get()
            except (EOFError, OSError):
                break
            if item == _SENTINEL:
                break
            job: _Job = item
            out_q.put(_Started(job_id=job.job_id))
            try:
                outcome = runner(job.spec, env)
                out_q.put(_Result(job_id=job.job_id, outcome=outcome))
            except Exception as exc:
                out_q.put(
                    _Result(
                        job_id=job.job_id,
                        outcome=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    finally:
        if env is not None:
            with contextlib.suppress(Exception):
                env.dispose()


def _crash_outcome(spec: TrialSpec, error: str) -> TrialOutcome:
    from optimaze.trials.param_trial import _config_hash

    return TrialOutcome(
        trial_id=spec.trial_id,
        instance_id=spec.instance_id,
        config=dict(spec.config),
        config_hash=_config_hash(spec.config),
        solve_time_s=0.0,
        objective=None,
        gap=None,
        bb_nodes=None,
        status=-1,
        hit_time_limit=False,
        error=error,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=0.0,
        log_path=str(spec.log_path) if spec.log_path is not None else None,
        rationale=spec.rationale,
    )


@dataclass
class _InFlight:
    job_id: str
    spec: TrialSpec
    future: Future
    worker_idx: int
    deadline: float
    started: bool = False
    attempts: int = 0


class TrialPool:
    """Persistent multi-process pool that keeps Gurobi `Env` instances warm."""

    def __init__(
        self,
        n_workers: int = 4,
        warmup: bool = True,
        runner_factory: Callable[[], TrialRunner] | None = None,
        watchdog_grace_s: float = 30.0,
    ) -> None:
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        self._ctx = mp.get_context("spawn")
        self._n_workers = n_workers
        self._warmup = warmup
        self._runner_factory = runner_factory
        self._grace = watchdog_grace_s

        self._out_q: mp.queues.Queue = self._ctx.Queue()
        self._in_qs: list[mp.queues.Queue] = []
        self._workers: list[mp.process.BaseProcess] = []
        self._lock = threading.Lock()
        self._in_flight: dict[str, _InFlight] = {}
        self._shutdown = threading.Event()
        self._next_worker = 0

        for i in range(n_workers):
            self._start_worker(i)

        self._reader = threading.Thread(target=self._reader_loop, name="TrialPool-reader", daemon=True)
        self._reader.start()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop, name="TrialPool-watchdog", daemon=True
        )
        self._watchdog.start()

    def _start_worker(self, idx: int) -> None:
        in_q: mp.queues.Queue = self._ctx.Queue()
        proc = self._ctx.Process(
            target=_worker_loop,
            args=(in_q, self._out_q, self._warmup, self._runner_factory),
            name=f"TrialPool-worker-{idx}",
            daemon=True,
        )
        proc.start()
        if idx < len(self._workers):
            self._workers[idx] = proc
            self._in_qs[idx] = in_q
        else:
            self._workers.append(proc)
            self._in_qs.append(in_q)

    def submit(self, spec: TrialSpec) -> Future:
        """Non-blocking submit. Future resolves to a TrialOutcome."""
        if self._shutdown.is_set():
            raise RuntimeError("TrialPool is shut down")
        future: Future = Future()
        job_id = uuid.uuid4().hex
        with self._lock:
            worker_idx = self._next_worker
            self._next_worker = (self._next_worker + 1) % self._n_workers
            # Deadline starts when the worker actually picks the job up (see the
            # _Started handling in _reader_loop), NOT at submit time — otherwise a
            # job waiting behind a slow one is killed before it ever runs.
            self._in_flight[job_id] = _InFlight(
                job_id=job_id,
                spec=spec,
                future=future,
                worker_idx=worker_idx,
                deadline=float("inf"),
            )
            self._in_qs[worker_idx].put(_Job(job_id=job_id, spec=spec))
        return future

    def submit_many(self, specs: list[TrialSpec]) -> list[Future]:
        return [self.submit(s) for s in specs]

    def _reader_loop(self) -> None:
        while not self._shutdown.is_set():
            try:
                item = self._out_q.get(timeout=0.1)
            except queue_mod.Empty:
                continue
            except (EOFError, OSError):
                return
            if isinstance(item, _Started):
                with self._lock:
                    started = self._in_flight.get(item.job_id)
                    if started is not None:
                        started.started = True
                        started.deadline = (
                            time.monotonic() + float(started.spec.timeout_s) + self._grace
                        )
                continue
            if not isinstance(item, _Result):
                continue
            with self._lock:
                info = self._in_flight.pop(item.job_id, None)
            if info is None:
                continue
            if item.outcome is not None:
                info.future.set_result(item.outcome)
            else:
                info.future.set_result(
                    _crash_outcome(info.spec, item.error or "worker error")
                )

    def _watchdog_loop(self) -> None:
        while not self._shutdown.is_set():
            time.sleep(0.5)
            now = time.monotonic()
            stale: list[_InFlight] = []
            with self._lock:
                for info in list(self._in_flight.values()):
                    if now > info.deadline:
                        stale.append(info)
                        self._in_flight.pop(info.job_id, None)
            for info in stale:
                self._kill_and_replace(info.worker_idx)
                info.future.set_result(_crash_outcome(info.spec, "worker timeout"))
            # Detect dead workers and re-queue their in-flight jobs as crashes.
            dead_indices: list[int] = []
            with self._lock:
                for idx, proc in enumerate(self._workers):
                    if not proc.is_alive():
                        dead_indices.append(idx)
            for idx in dead_indices:
                self._handle_dead_worker(idx)

    def _handle_dead_worker(self, idx: int) -> None:
        crashed: list[_InFlight] = []
        with self._lock:
            for jid, info in list(self._in_flight.items()):
                if info.worker_idx == idx and info.started:
                    crashed.append(info)
                    self._in_flight.pop(jid, None)
            proc = self._workers[idx]
            if not proc.is_alive() and not self._shutdown.is_set():
                self._start_worker(idx)
        for info in crashed:
            info.future.set_result(_crash_outcome(info.spec, "worker crashed"))
        # Jobs merely queued on the dead worker (never started) are re-queued,
        # not lost.
        self._resubmit_orphans(idx)

    def _kill_and_replace(self, idx: int) -> None:
        with self._lock:
            proc = self._workers[idx]
        try:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(proc.pid, signal.SIGKILL)
                    proc.join(timeout=1.0)
        except Exception:
            pass
        if not self._shutdown.is_set():
            with self._lock:
                self._start_worker(idx)
            self._resubmit_orphans(idx)

    def _resubmit_orphans(self, idx: int) -> None:
        """Re-queue not-yet-started jobs that were waiting on a killed/replaced worker.

        The started job that triggered the kill is resolved by the caller; only
        jobs still waiting in that worker's queue are moved to a live worker.
        Without this, replacing a worker silently drops its queued jobs.
        """
        if self._shutdown.is_set():
            return
        give_up: list[_InFlight] = []
        with self._lock:
            orphans = [
                info
                for info in self._in_flight.values()
                if info.worker_idx == idx and not info.started
            ]
            for info in orphans:
                self._in_flight.pop(info.job_id, None)
            for info in orphans:
                if info.attempts >= _MAX_RESUBMITS:
                    give_up.append(info)
                    continue
                info.attempts += 1
                new_idx = self._next_worker
                self._next_worker = (self._next_worker + 1) % self._n_workers
                info.worker_idx = new_idx
                info.deadline = float("inf")
                self._in_qs[new_idx].put(_Job(job_id=info.job_id, spec=info.spec))
                self._in_flight[info.job_id] = info
        for info in give_up:
            info.future.set_result(_crash_outcome(info.spec, "worker crashed"))

    def shutdown(self, wait: bool = True, kill_after_s: float = 5.0) -> None:
        if self._shutdown.is_set():
            return
        self._shutdown.set()
        for q in self._in_qs:
            with contextlib.suppress(Exception):
                q.put(_SENTINEL)
        if wait:
            deadline = time.monotonic() + kill_after_s
            for proc in self._workers:
                remaining = max(0.0, deadline - time.monotonic())
                proc.join(timeout=remaining)
            for proc in self._workers:
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.terminate()
                        proc.join(timeout=1.0)
                if proc.is_alive():
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(proc.pid, signal.SIGKILL)
                    proc.join(timeout=1.0)
        # Fail any remaining in-flight futures so callers don't block forever.
        with self._lock:
            pending = list(self._in_flight.values())
            self._in_flight.clear()
        for info in pending:
            if not info.future.done():
                info.future.set_result(_crash_outcome(info.spec, "pool shutdown"))

    def __enter__(self) -> TrialPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()


__all__ = ["TrialPool", "TrialRunner"]
