"""Schedule informative trials over a set of MIPLIB instances.

Implements two strategies for proposing configs:
  - "lhs_only": Latin Hypercube Sampling across the 9-dim ConfigSpace.
  - "lhs_then_bandit": LHS for the initial pool, then adaptive follow-up that
    perturbs the best-so-far per instance and fills unexplored regions via
    k-means cluster centroids.
  - "random": uniform random sampling (mostly a baseline / comparison knob).

v1 uses a cheap "distance from nearest explored point" proxy in place of a
proper Bayesian acquisition function. A real GP surrogate would be heavier
than we want before the offline pipeline produces enough data to justify it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import qmc

from optimaze.agents.perf_differ import STATUS_ERROR
from optimaze.core.config_space import ConfigSpace, ParamDef
from optimaze.core.trial_store import TrialOutcome
from optimaze.trials.param_trial import TrialSpec

if TYPE_CHECKING:
    from optimaze.harness.miplib_loader import MIPLIBInstance


_VALID_STRATEGIES: frozenset[str] = frozenset({"lhs_only", "lhs_then_bandit", "random"})


@dataclass
class TrialSchedule:
    """A set of configs to evaluate against one instance."""

    instance_id: str
    mps_path: Path
    configs: list[dict]

    def to_trial_specs(
        self,
        timeout_s: float = 120.0,
        log_dir: Path | None = None,
    ) -> list[TrialSpec]:
        specs: list[TrialSpec] = []
        for cfg in self.configs:
            log_path: Path | None = None
            if log_dir is not None:
                log_path = Path(log_dir) / f"{self.instance_id}.log"
            specs.append(
                TrialSpec(
                    instance_id=self.instance_id,
                    model_path=self.mps_path,
                    config=dict(cfg),
                    timeout_s=timeout_s,
                    log_path=log_path,
                )
            )
        return specs


def _normalize(p: ParamDef, value: float | int) -> float:
    span = float(p.high) - float(p.low)
    if span <= 0:
        return 0.0
    return (float(value) - float(p.low)) / span


def _normalize_config(space: ConfigSpace, config: dict) -> np.ndarray:
    return np.array(
        [_normalize(p, config[p.name]) for p in space if p.name in config],
        dtype=np.float64,
    )


def _config_from_unit(space: ConfigSpace, unit: np.ndarray) -> dict:
    cfg: dict = {}
    for i, p in enumerate(space):
        raw = float(p.low) + float(unit[i]) * (float(p.high) - float(p.low))
        if p.kind == "int":
            cfg[p.name] = int(round(np.clip(raw, p.low, p.high)))
        else:
            cfg[p.name] = float(np.clip(raw, p.low, p.high))
    return cfg


def _config_key(space: ConfigSpace, config: dict) -> str:
    return space.serialize(config)


class ActiveLearner:
    """Propose configs to trial against a set of MIPLIB instances."""

    def __init__(
        self,
        config_space: ConfigSpace,
        strategy: str = "lhs_then_bandit",
        rng: np.random.Generator | None = None,
        n_initial_per_instance: int = 5,
        n_total_per_instance: int = 10,
    ) -> None:
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'; expected one of {sorted(_VALID_STRATEGIES)}"
            )
        if n_initial_per_instance < 1:
            raise ValueError("n_initial_per_instance must be >= 1")
        if n_total_per_instance < n_initial_per_instance:
            raise ValueError("n_total_per_instance must be >= n_initial_per_instance")
        self.config_space = config_space
        self.strategy = strategy
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_initial_per_instance = n_initial_per_instance
        self.n_total_per_instance = n_total_per_instance

    def _lhs_unit_samples(self, n: int) -> np.ndarray:
        d = len(self.config_space)
        seed = int(self.rng.integers(0, 2**31 - 1))
        sampler = qmc.LatinHypercube(d=d, seed=seed)
        return sampler.random(n=n)

    def _random_unit_samples(self, n: int) -> np.ndarray:
        d = len(self.config_space)
        return self.rng.random((n, d))

    def _sample_configs(self, n: int) -> list[dict]:
        if n <= 0:
            return []
        if self.strategy == "random":
            unit = self._random_unit_samples(n * 2)
        else:
            unit = self._lhs_unit_samples(n * 2)

        out: list[dict] = []
        seen: set[str] = set()
        for row in unit:
            cfg = _config_from_unit(self.config_space, row)
            if not self.config_space.is_valid(cfg):
                continue
            key = _config_key(self.config_space, cfg)
            if key in seen:
                continue
            seen.add(key)
            out.append(cfg)
            if len(out) >= n:
                break

        while len(out) < n:
            cfg = self.config_space.sample(self.rng)
            key = _config_key(self.config_space, cfg)
            if key in seen:
                continue
            seen.add(key)
            out.append(cfg)
        return out

    def initial_schedule(
        self,
        instances: list[MIPLIBInstance],
    ) -> list[TrialSchedule]:
        schedules: list[TrialSchedule] = []
        default_cfg = self.config_space.default()
        default_key = _config_key(self.config_space, default_cfg)

        for inst in instances:
            sampled = self._sample_configs(max(self.n_initial_per_instance - 1, 0))
            configs: list[dict] = [default_cfg]
            seen = {default_key}
            for cfg in sampled:
                key = _config_key(self.config_space, cfg)
                if key in seen:
                    continue
                seen.add(key)
                configs.append(cfg)
                if len(configs) >= self.n_initial_per_instance:
                    break
            while len(configs) < self.n_initial_per_instance:
                cfg = self.config_space.sample(self.rng)
                key = _config_key(self.config_space, cfg)
                if key in seen:
                    continue
                seen.add(key)
                configs.append(cfg)
            schedules.append(
                TrialSchedule(
                    instance_id=inst.name,
                    mps_path=inst.mps_path,
                    configs=configs,
                )
            )
        return schedules

    def followup_schedule(
        self,
        instances: list[MIPLIBInstance],
        existing_outcomes: list[TrialOutcome],
    ) -> list[TrialSchedule]:
        by_instance: dict[str, list[TrialOutcome]] = {}
        for o in existing_outcomes:
            by_instance.setdefault(o.instance_id, []).append(o)

        schedules: list[TrialSchedule] = []
        for inst in instances:
            outcomes = by_instance.get(inst.name, [])
            remaining = self.n_total_per_instance - len(outcomes)
            if remaining <= 0:
                schedules.append(
                    TrialSchedule(instance_id=inst.name, mps_path=inst.mps_path, configs=[])
                )
                continue

            if self.strategy == "lhs_only" or not outcomes:
                configs = self._sample_configs(remaining)
                schedules.append(
                    TrialSchedule(
                        instance_id=inst.name,
                        mps_path=inst.mps_path,
                        configs=configs,
                    )
                )
                continue

            usable = [o for o in outcomes if o.status != STATUS_ERROR and o.error is None]
            best = self._best_outcome(usable)
            configs = self._adaptive_configs(remaining, outcomes, best)
            schedules.append(
                TrialSchedule(
                    instance_id=inst.name,
                    mps_path=inst.mps_path,
                    configs=configs,
                )
            )
        return schedules

    def _best_outcome(self, outcomes: list[TrialOutcome]) -> TrialOutcome | None:
        candidates = [o for o in outcomes if o.solve_time_s > 0]
        if not candidates:
            return None
        return min(candidates, key=lambda o: o.solve_time_s)

    def _adaptive_configs(
        self,
        n: int,
        outcomes: list[TrialOutcome],
        best: TrialOutcome | None,
    ) -> list[dict]:
        n_perturb = n // 2 if best is not None else 0
        n_explore = n - n_perturb

        seen: set[str] = set()
        for o in outcomes:
            seen.add(_config_key(self.config_space, o.config))

        configs: list[dict] = []

        # Perturbations of the best-so-far.
        attempts = 0
        while best is not None and len(configs) < n_perturb and attempts < n_perturb * 20:
            attempts += 1
            cfg = self.config_space.nearby(best.config, self.rng)
            if not self.config_space.is_valid(cfg):
                continue
            key = _config_key(self.config_space, cfg)
            if key in seen:
                continue
            seen.add(key)
            configs.append(cfg)

        # Fill in via cluster centroids of an LHS candidate pool, picking
        # centroids in clusters with no existing point.
        explore = self._explore_centroids(n_explore, outcomes, seen)
        for cfg in explore:
            key = _config_key(self.config_space, cfg)
            if key in seen:
                continue
            seen.add(key)
            configs.append(cfg)

        # Backfill if we somehow came up short.
        while len(configs) < n:
            cfg = self.config_space.sample(self.rng)
            key = _config_key(self.config_space, cfg)
            if key in seen:
                continue
            seen.add(key)
            configs.append(cfg)
        return configs[:n]

    def _explore_centroids(
        self,
        n: int,
        outcomes: list[TrialOutcome],
        already_seen: set[str],
    ) -> list[dict]:
        if n <= 0:
            return []

        pool_size = max(n * 8, 32)
        pool = self._sample_configs(pool_size)
        pool = [c for c in pool if _config_key(self.config_space, c) not in already_seen]
        if not pool:
            return []

        explored = [
            _normalize_config(self.config_space, o.config)
            for o in outcomes
            if self.config_space.is_valid(o.config)
        ]
        if not explored:
            return pool[:n]

        explored_arr = np.vstack(explored)
        pool_arr = np.vstack([_normalize_config(self.config_space, c) for c in pool])

        # Cheap "cluster": assign pool points to nearest explored point; pick
        # the pool points farthest from any explored point (one per round).
        chosen: list[dict] = []
        chosen_arr: list[np.ndarray] = []
        for _ in range(min(n, len(pool))):
            dists_to_explored = np.min(
                np.linalg.norm(pool_arr[:, None, :] - explored_arr[None, :, :], axis=2),
                axis=1,
            )
            if chosen_arr:
                chosen_stack = np.vstack(chosen_arr)
                dists_to_chosen = np.min(
                    np.linalg.norm(pool_arr[:, None, :] - chosen_stack[None, :, :], axis=2),
                    axis=1,
                )
                dists = np.minimum(dists_to_explored, dists_to_chosen)
            else:
                dists = dists_to_explored
            idx = int(np.argmax(dists))
            chosen.append(pool[idx])
            chosen_arr.append(pool_arr[idx])
            # Mask the picked point so we don't pick it again.
            pool_arr[idx] = np.full_like(pool_arr[idx], np.nan)
        return chosen

    def expected_information_gain(
        self,
        instance: MIPLIBInstance,
        config: dict,
        existing_outcomes: list[TrialOutcome],
    ) -> float:
        candidate = _normalize_config(self.config_space, config)
        relevant = [
            _normalize_config(self.config_space, o.config)
            for o in existing_outcomes
            if o.instance_id == instance.name and self.config_space.is_valid(o.config)
        ]
        if not relevant:
            return float(np.sqrt(len(self.config_space)))
        explored = np.vstack(relevant)
        dists = np.linalg.norm(explored - candidate[None, :], axis=1)
        return float(np.min(dists))


__all__ = ["ActiveLearner", "TrialSchedule"]
