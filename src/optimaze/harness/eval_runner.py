"""Orchestrate active-learning trial runs across a MIPLIB tier.

Coordinates `MIPLIBLoader`, `ActiveLearner`, `TrialPool`, and `TrialStore` to
produce an `EvalReport` summarizing speedup, improvement, and optimality rate
relative to the default-config baseline.

Resume support: any (instance_id, config_hash) pair already present in the
trial_store is skipped, so long evaluations can survive interruptions.
"""

from __future__ import annotations

import hashlib
import json
import logging
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)

from optimaze.agents.perf_differ import (
    STATUS_ERROR,
    STATUS_INFEASIBLE,
    STATUS_OPTIMAL,
)
from optimaze.core.config_space import ConfigSpace
from optimaze.core.trial_store import TrialOutcome, TrialStore
from optimaze.harness.active_learner import ActiveLearner, TrialSchedule
from optimaze.trials.param_trial import TrialSpec
from optimaze.trials.trial_pool import TrialPool

if TYPE_CHECKING:
    from optimaze.harness.miplib_loader import MIPLIBInstance, MIPLIBLoader

logger = logging.getLogger(__name__)

_SPEEDUP_CAP = 10.0
_IMPROVEMENT_THRESHOLD = 1.10
_DEFAULT_ROUNDS = 3


@dataclass
class EvalReport:
    tier: str
    n_instances: int
    n_trials: int
    median_speedup: float
    pct_improved: float
    pct_optimal: float
    per_instance: dict[str, dict] = field(default_factory=dict)


def _config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _is_usable_for_speedup(o: TrialOutcome) -> bool:
    if o.error is not None or o.status == STATUS_ERROR:
        return False
    if o.status == STATUS_INFEASIBLE:
        return False
    return o.solve_time_s > 0


def _is_optimal(o: TrialOutcome) -> bool:
    return o.status == STATUS_OPTIMAL and o.error is None


def _compute_speedup(baseline: TrialOutcome, best: TrialOutcome) -> float:
    baseline_usable = _is_usable_for_speedup(baseline)
    best_usable = _is_usable_for_speedup(best)
    if not best_usable:
        return 1.0
    if not baseline_usable:
        return _SPEEDUP_CAP if _is_optimal(best) else 1.0
    if baseline.hit_time_limit and _is_optimal(best):
        return _SPEEDUP_CAP
    raw = baseline.solve_time_s / max(best.solve_time_s, 1e-9)
    return float(min(raw, _SPEEDUP_CAP))


class EvalRunner:
    """Run scheduled trials across a tier and summarize results."""

    def __init__(
        self,
        loader: MIPLIBLoader,
        config_space: ConfigSpace,
        active_learner: ActiveLearner | None = None,
        trial_store: TrialStore | None = None,
        pool_workers: int = 4,
        timeout_per_trial_s: float = 120.0,
        log_dir: Path | None = None,
    ) -> None:
        self.loader = loader
        self.config_space = config_space
        self.active_learner = (
            active_learner if active_learner is not None else ActiveLearner(config_space)
        )
        self.trial_store = trial_store if trial_store is not None else TrialStore()
        self.pool_workers = pool_workers
        self.timeout_per_trial_s = timeout_per_trial_s
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._owned_pool: TrialPool | None = None

    def _instances_for_tier(self, tier: str) -> list[MIPLIBInstance]:
        return list(self.loader.iter(tier=tier))

    def _already_run(self, instance_id: str | None = None) -> set[tuple[str, str]]:
        outcomes = (
            self.trial_store.query(instance_id=instance_id)
            if instance_id is not None
            else self.trial_store.all_outcomes()
        )
        return {(o.instance_id, o.config_hash) for o in outcomes}

    def _filter_schedule(
        self,
        schedule: TrialSchedule,
        already_run: set[tuple[str, str]],
    ) -> TrialSchedule:
        kept: list[dict] = []
        for cfg in schedule.configs:
            key = (schedule.instance_id, _config_hash(cfg))
            if key in already_run:
                continue
            kept.append(cfg)
            already_run.add(key)
        return TrialSchedule(
            instance_id=schedule.instance_id,
            mps_path=schedule.mps_path,
            configs=kept,
        )

    def _make_pool(self) -> TrialPool:
        if self._owned_pool is None:
            self._owned_pool = TrialPool(n_workers=self.pool_workers)
        return self._owned_pool

    def _shutdown_pool(self) -> None:
        if self._owned_pool is not None:
            self._owned_pool.shutdown()
            self._owned_pool = None

    def _run_specs(self, specs: list[TrialSpec]) -> list[TrialOutcome]:
        if not specs:
            return []
        pool = self._make_pool()
        futures: list[Future] = pool.submit_many(specs)
        outcomes: list[TrialOutcome] = []
        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            transient=True,
        ) as progress:
            task_id = progress.add_task("trials", total=len(futures))
            for fut in futures:
                outcome = fut.result()
                self.trial_store.record(outcome)
                outcomes.append(outcome)
                progress.advance(task_id)
        return outcomes

    def _schedule_to_specs(self, schedule: TrialSchedule) -> list[TrialSpec]:
        return schedule.to_trial_specs(
            timeout_s=self.timeout_per_trial_s,
            log_dir=self.log_dir,
        )

    def baselines(self, tier: str) -> dict[str, TrialOutcome]:
        instances = self._instances_for_tier(tier)
        default_cfg = self.config_space.default()
        default_hash = _config_hash(default_cfg)

        to_run: list[TrialSpec] = []
        result: dict[str, TrialOutcome] = {}
        for inst in instances:
            existing = self.trial_store.query(instance_id=inst.name)
            cached = next(
                (o for o in existing if o.config_hash == default_hash and o.error is None),
                None,
            )
            if cached is not None:
                result[inst.name] = cached
                continue
            log_path: Path | None = None
            if self.log_dir is not None:
                log_path = self.log_dir / f"{inst.name}.baseline.log"
            to_run.append(
                TrialSpec(
                    instance_id=inst.name,
                    model_path=inst.mps_path,
                    config=dict(default_cfg),
                    timeout_s=self.timeout_per_trial_s,
                    log_path=log_path,
                    rationale="baseline",
                )
            )
        outcomes = self._run_specs(to_run)
        for outcome in outcomes:
            if outcome.error is None or outcome.instance_id not in result:
                result[outcome.instance_id] = outcome
        return result

    def run_tier(
        self,
        tier: str,
        *,
        max_trials_per_instance: int | None = None,
        resume: bool = True,
    ) -> EvalReport:
        instances = self._instances_for_tier(tier)
        if not instances:
            self._shutdown_pool()
            return EvalReport(
                tier=tier,
                n_instances=0,
                n_trials=0,
                median_speedup=1.0,
                pct_improved=0.0,
                pct_optimal=0.0,
                per_instance={},
            )

        if max_trials_per_instance is not None:
            self.active_learner.n_total_per_instance = max(
                max_trials_per_instance,
                self.active_learner.n_initial_per_instance,
            )

        try:
            baselines = self.baselines(tier)

            already_run = self._already_run() if resume else set()

            initial = self.active_learner.initial_schedule(instances)
            filtered_initial = [self._filter_schedule(s, already_run) for s in initial]
            initial_specs: list[TrialSpec] = []
            for schedule in filtered_initial:
                initial_specs.extend(self._schedule_to_specs(schedule))
            self._run_specs(initial_specs)

            for _ in range(_DEFAULT_ROUNDS):
                existing = self.trial_store.all_outcomes()
                followup = self.active_learner.followup_schedule(instances, existing)
                followup = [self._filter_schedule(s, already_run) for s in followup]
                followup_specs: list[TrialSpec] = []
                for schedule in followup:
                    followup_specs.extend(self._schedule_to_specs(schedule))
                if not followup_specs:
                    break
                self._run_specs(followup_specs)

            all_outcomes: list[TrialOutcome] = []
            for inst in instances:
                all_outcomes.extend(self.trial_store.query(instance_id=inst.name))

            return self._summarize_with_baselines(tier, instances, all_outcomes, baselines)
        finally:
            self._shutdown_pool()

    def summarize(self, outcomes: list[TrialOutcome]) -> EvalReport:
        by_instance: dict[str, list[TrialOutcome]] = {}
        for o in outcomes:
            by_instance.setdefault(o.instance_id, []).append(o)

        default_hash = _config_hash(self.config_space.default())
        baselines: dict[str, TrialOutcome] = {}
        for inst_id, lst in by_instance.items():
            for o in lst:
                if o.config_hash == default_hash and o.error is None:
                    baselines[inst_id] = o
                    break

        tier = self._infer_tier(list(by_instance.keys()))
        # Pseudo-instance list from outcome IDs.
        instances = [_PseudoInstance(name) for name in by_instance]
        return self._summarize_with_baselines(tier, instances, outcomes, baselines)

    def _infer_tier(self, instance_ids: list[str]) -> str:
        for inst_id in instance_ids:
            inst = self.loader.get(inst_id) if hasattr(self.loader, "get") else None
            if inst is not None:
                return inst.tier
        return "unknown"

    def _summarize_with_baselines(
        self,
        tier: str,
        instances: list,
        outcomes: list[TrialOutcome],
        baselines: dict[str, TrialOutcome],
    ) -> EvalReport:
        by_instance: dict[str, list[TrialOutcome]] = {}
        for o in outcomes:
            by_instance.setdefault(o.instance_id, []).append(o)

        speedups: list[float] = []
        improved = 0
        optimal_solved = 0
        per_instance: dict[str, dict] = {}
        n_with_baseline = 0

        for inst in instances:
            inst_id = inst.name
            lst = by_instance.get(inst_id, [])
            baseline = baselines.get(inst_id)
            usable = [o for o in lst if _is_usable_for_speedup(o)]
            best = min(usable, key=lambda o: o.solve_time_s) if usable else None

            best_speedup: float
            if baseline is not None and best is not None:
                best_speedup = _compute_speedup(baseline, best)
                speedups.append(best_speedup)
                n_with_baseline += 1
                if best_speedup >= _IMPROVEMENT_THRESHOLD:
                    improved += 1
            else:
                best_speedup = 1.0

            if best is not None and _is_optimal(best):
                optimal_solved += 1

            per_instance[inst_id] = {
                "best_speedup": best_speedup,
                "n_trials": len(lst),
                "baseline_time_s": baseline.solve_time_s if baseline is not None else None,
                "best_time_s": best.solve_time_s if best is not None else None,
                "best_status": best.status if best is not None else None,
            }

        n_instances = len(instances)
        median_speedup = float(median(speedups)) if speedups else 1.0
        pct_improved = improved / n_with_baseline if n_with_baseline > 0 else 0.0
        pct_optimal = optimal_solved / n_instances if n_instances > 0 else 0.0

        return EvalReport(
            tier=tier,
            n_instances=n_instances,
            n_trials=len(outcomes),
            median_speedup=median_speedup,
            pct_improved=pct_improved,
            pct_optimal=pct_optimal,
            per_instance=per_instance,
        )


@dataclass
class _PseudoInstance:
    """Minimal stand-in used when summarize() is called without loader context."""

    name: str


__all__ = ["EvalReport", "EvalRunner"]
