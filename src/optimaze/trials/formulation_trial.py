"""Run a single formulation-rewrite Gurobi trial."""

from __future__ import annotations

import ast
import hashlib
import json
import textwrap
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optimaze.core.trial_store import TrialOutcome
from optimaze.formulation import safe_eval

if TYPE_CHECKING:
    from optimaze.formulation.rewriter import RewriteSuggestion


@dataclass
class FormulationTrialSpec:
    """Specification of a single formulation-rewrite trial."""

    instance_id: str
    original_source_path: Path
    rewritten_source: str
    param_config: dict[str, Any]
    timeout_s: float = 120.0
    log_path: Path | None = None
    seed: int | None = None
    rewrite_suggestion: RewriteSuggestion | None = None
    trial_id: str = field(default_factory=lambda: uuid.uuid4().hex)


def _config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _build_config_block(config: dict[str, Any], timeout_s: float, seed: int | None) -> str:
    params = dict(config)
    params.setdefault("TimeLimit", float(timeout_s))
    if seed is not None:
        params.setdefault("Seed", int(seed))
    params_json = json.dumps(params, default=str)
    return textwrap.dedent(
        f"""
        # --- optimaze param injection (auto-generated) ---
        import json as _optimaze_cfg_json
        _OPTIMAZE_PARAMS = _optimaze_cfg_json.loads({params_json!r})
        try:
            import gurobipy as _optimaze_cfg_gp
            _optimaze_cfg_orig_init = _optimaze_cfg_gp.Model.__init__

            def _optimaze_cfg_patched_init(self, *args, **kwargs):
                _optimaze_cfg_orig_init(self, *args, **kwargs)
                for _k, _v in _OPTIMAZE_PARAMS.items():
                    try:
                        self.setParam(_k, _v)
                    except Exception:
                        pass

            _optimaze_cfg_gp.Model.__init__ = _optimaze_cfg_patched_init
        except Exception:
            pass
        # --- end optimaze param injection ---
        """
    ).strip("\n")


def _last_import_end_line(source: str) -> int:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    last = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = getattr(node, "end_lineno", node.lineno) or node.lineno
            if end > last:
                last = end
        else:
            break
    return last


def _inject_param_config(
    source: str,
    config: dict[str, Any],
    timeout_s: float,
    seed: int | None,
) -> str:
    block = _build_config_block(config, timeout_s, seed)
    lines = source.splitlines(keepends=True)
    insert_at = _last_import_end_line(source)
    insert_at = min(insert_at, len(lines))
    before = "".join(lines[:insert_at])
    after = "".join(lines[insert_at:])
    if before and not before.endswith("\n"):
        before += "\n"
    return before + block + "\n" + after


def _outcome_from_safe_result(
    spec: FormulationTrialSpec,
    result: safe_eval.SafeEvalResult,
    started_at: datetime,
    wall_start: float,
) -> TrialOutcome:
    rationale: str | None = None
    if spec.rewrite_suggestion is not None:
        rationale = (
            f"{spec.rewrite_suggestion.rewrite_type}: "
            f"{spec.rewrite_suggestion.description}"
        )

    if not result.success:
        return TrialOutcome(
            trial_id=spec.trial_id,
            instance_id=spec.instance_id,
            config=dict(spec.param_config),
            config_hash=_config_hash(spec.param_config),
            solve_time_s=0.0,
            objective=None,
            gap=None,
            bb_nodes=None,
            status=-1,
            hit_time_limit=False,
            error=result.error,
            started_at=started_at,
            duration_wall_s=time.perf_counter() - wall_start,
            log_path=str(spec.log_path) if spec.log_path is not None else None,
            rationale=rationale,
        )

    status = result.status if result.status is not None else 0
    return TrialOutcome(
        trial_id=spec.trial_id,
        instance_id=spec.instance_id,
        config=dict(spec.param_config),
        config_hash=_config_hash(spec.param_config),
        solve_time_s=result.runtime_s,
        objective=result.objective,
        gap=result.gap,
        bb_nodes=result.nodes,
        status=status,
        hit_time_limit=False,
        error=None,
        started_at=started_at,
        duration_wall_s=time.perf_counter() - wall_start,
        log_path=str(spec.log_path) if spec.log_path is not None else None,
        rationale=rationale,
    )


def run_formulation_trial(spec: FormulationTrialSpec) -> TrialOutcome:
    """Run a rewritten Gurobi model source with injected params, return TrialOutcome."""
    started_at = datetime.now(timezone.utc)
    wall_start = time.perf_counter()

    injected = _inject_param_config(
        spec.rewritten_source,
        spec.param_config,
        spec.timeout_s,
        spec.seed,
    )

    result = safe_eval.run_for_metrics(injected, timeout_s=spec.timeout_s)
    return _outcome_from_safe_result(spec, result, started_at, wall_start)


__all__ = ["FormulationTrialSpec", "run_formulation_trial"]
