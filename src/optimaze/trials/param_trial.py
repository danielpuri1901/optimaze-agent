"""Run a single parameter-only Gurobi trial."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from optimaze.core.config_space import ConfigSpace
from optimaze.core.trial_store import TrialOutcome


@dataclass
class TrialSpec:
    """Specification of a single parameter trial."""

    instance_id: str
    model_path: Path
    config: dict[str, Any]
    timeout_s: float = 120.0
    log_path: Path | None = None
    seed: int | None = None
    trial_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    rationale: str | None = None


def _config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _failure(
    spec: TrialSpec,
    error: str,
    started_at: datetime,
    wall_start: float,
) -> TrialOutcome:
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
        started_at=started_at,
        duration_wall_s=time.perf_counter() - wall_start,
        log_path=str(spec.log_path) if spec.log_path is not None else None,
        rationale=spec.rationale,
    )


def run_param_trial(spec: TrialSpec, env: Any | None = None) -> TrialOutcome:
    """Apply `spec.config` to a Gurobi model loaded from `spec.model_path` and solve.

    Runs in the calling process. The `env` argument lets a warm worker reuse a
    single `gurobipy.Env`; if omitted, a transient env is created.
    """
    started_at = datetime.now(timezone.utc)
    wall_start = time.perf_counter()

    model_path = Path(spec.model_path)
    if not model_path.exists():
        return _failure(spec, f"model file not found: {model_path}", started_at, wall_start)

    try:
        import gurobipy as gp
        from gurobipy import GRB
    except Exception as exc:  # pragma: no cover - exercised only without gurobipy
        return _failure(spec, f"gurobipy import failed: {exc}", started_at, wall_start)

    owned_env = False
    try:
        if env is None:
            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.start()
            owned_env = True

        try:
            model = gp.read(str(model_path), env=env)
        except gp.GurobiError as exc:
            return _failure(spec, f"model read failed: {exc}", started_at, wall_start)

        try:
            model.setParam("LogToConsole", 0)
            if spec.log_path is not None:
                Path(spec.log_path).parent.mkdir(parents=True, exist_ok=True)
                model.setParam("LogFile", str(spec.log_path))
            model.setParam("TimeLimit", float(spec.timeout_s))
            if spec.seed is not None:
                model.setParam("Seed", int(spec.seed))

            ConfigSpace().apply_to_model(model, spec.config)

            # Measure the solve with our own wall clock. Gurobi's model.Runtime
            # is unreliable under heavy system load (observed: 110s reported for
            # an 8.9s solve), so we never trust it for the speedup metric.
            solve_wall_start = time.perf_counter()
            model.optimize()
            solve_time_s = time.perf_counter() - solve_wall_start

            status = int(model.Status)
            hit_time_limit = status == GRB.TIME_LIMIT

            objective: float | None
            try:
                objective = float(model.ObjVal)
                if math.isinf(objective) or math.isnan(objective):
                    objective = None
            except (gp.GurobiError, AttributeError):
                objective = None

            try:
                gap_val = float(model.MIPGap)
                gap = None if math.isnan(gap_val) else gap_val
            except (gp.GurobiError, AttributeError):
                gap = None

            try:
                bb_nodes = int(model.NodeCount)
            except (gp.GurobiError, AttributeError):
                bb_nodes = None

            return TrialOutcome(
                trial_id=spec.trial_id,
                instance_id=spec.instance_id,
                config=dict(spec.config),
                config_hash=_config_hash(spec.config),
                solve_time_s=solve_time_s,
                objective=objective,
                gap=gap,
                bb_nodes=bb_nodes,
                status=status,
                hit_time_limit=hit_time_limit,
                error=None,
                started_at=started_at,
                duration_wall_s=time.perf_counter() - wall_start,
                log_path=str(spec.log_path) if spec.log_path is not None else None,
                rationale=spec.rationale,
            )
        finally:
            with contextlib.suppress(Exception):
                model.dispose()
    except gp.GurobiError as exc:
        return _failure(spec, f"GurobiError: {exc}", started_at, wall_start)
    except Exception as exc:
        return _failure(spec, f"{type(exc).__name__}: {exc}", started_at, wall_start)
    finally:
        if owned_env and env is not None:
            with contextlib.suppress(Exception):
                env.dispose()


__all__ = ["TrialSpec", "run_param_trial"]
