"""Rank trials, compute bandit reward, and explain why one config beat another."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from optimaze.agents.llm_client import LLMClient, LLMError
from optimaze.core.trial_store import TrialOutcome

STATUS_OPTIMAL = 2
STATUS_INFEASIBLE = 3
STATUS_TIME_LIMIT = 9
STATUS_ERROR = -1

_REWARD_NO_BASELINE = 0.2
_REWARD_CLIP_MAX = 5.0
_SMALL_GAP_THRESHOLD = 0.05


@dataclass
class RankedTrial:
    outcome: TrialOutcome
    rank: int
    reward: float
    is_best_so_far: bool


@dataclass
class DiffReport:
    ranking: list[RankedTrial]
    best: TrialOutcome
    baseline: TrialOutcome | None
    explanation: str
    improvement_pct: float


def _is_optimal(o: TrialOutcome) -> bool:
    return o.status == STATUS_OPTIMAL and o.error is None


def _is_small_gap_timeout(o: TrialOutcome) -> bool:
    if o.error is not None:
        return False
    if not o.hit_time_limit and o.status != STATUS_TIME_LIMIT:
        return False
    return o.gap is not None and o.gap < _SMALL_GAP_THRESHOLD


def _is_usable(o: TrialOutcome) -> bool:
    if o.error is not None or o.status == STATUS_ERROR:
        return False
    return o.status != STATUS_INFEASIBLE


def _tier(o: TrialOutcome) -> int:
    if not _is_usable(o):
        return 3
    if _is_optimal(o):
        return 0
    if _is_small_gap_timeout(o):
        return 1
    return 2


def _sort_key(o: TrialOutcome) -> tuple[int, float, int]:
    nodes = o.bb_nodes if o.bb_nodes is not None else 2**31 - 1
    return (_tier(o), o.solve_time_s, nodes)


class PerfDiffer:
    """Ranks trials, computes normalized bandit rewards, and explains diffs."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    def compute_reward(
        self,
        outcome: TrialOutcome,
        baseline: TrialOutcome | None,
    ) -> float:
        if outcome.error is not None or outcome.status == STATUS_ERROR:
            return 0.0
        if outcome.status == STATUS_INFEASIBLE:
            return 0.0

        hit_limit = outcome.hit_time_limit or outcome.status == STATUS_TIME_LIMIT
        gap = outcome.gap if outcome.gap is not None else 0.0

        if hit_limit and gap >= _SMALL_GAP_THRESHOLD:
            return 0.0

        if baseline is None:
            return _REWARD_NO_BASELINE

        baseline_time = max(baseline.solve_time_s, 1e-9)
        trial_time = max(outcome.solve_time_s, 1e-9)
        raw = baseline_time / trial_time
        clipped = min(max(raw, 0.0), _REWARD_CLIP_MAX)
        reward = clipped / _REWARD_CLIP_MAX

        if hit_limit:
            reward *= 1.0 - min(gap, 1.0)

        return reward

    def rank(
        self,
        trials: list[TrialOutcome],
        baseline: TrialOutcome | None = None,
    ) -> DiffReport:
        if not trials:
            raise ValueError("cannot rank empty list")

        effective_baseline = baseline
        if effective_baseline is None:
            optimal = [t for t in trials if _is_optimal(t)]
            if optimal:
                effective_baseline = max(optimal, key=lambda o: o.solve_time_s)

        ordered = sorted(trials, key=_sort_key)
        ranking: list[RankedTrial] = []
        for idx, outcome in enumerate(ordered, start=1):
            reward = self.compute_reward(outcome, effective_baseline)
            ranking.append(
                RankedTrial(
                    outcome=outcome,
                    rank=idx,
                    reward=reward,
                    is_best_so_far=(idx == 1),
                )
            )

        best = ordered[0]

        improvement_pct = 0.0
        if baseline is not None and baseline.solve_time_s > 0:
            improvement_pct = (
                (baseline.solve_time_s - best.solve_time_s) / baseline.solve_time_s * 100.0
            )

        explanation = self.explain(ranking, config_diffs=None)

        return DiffReport(
            ranking=ranking,
            best=best,
            baseline=baseline,
            explanation=explanation,
            improvement_pct=improvement_pct,
        )

    def explain(
        self,
        ranking: list[RankedTrial],
        config_diffs: dict | None = None,
    ) -> str:
        if not ranking:
            return "No trials to explain."

        if self.llm_client is not None:
            try:
                return self._explain_with_llm(ranking)
            except (LLMError, Exception):  # noqa: BLE001
                pass

        return self._explain_template(ranking)

    def diff_configs(
        self,
        config_a: dict,
        config_b: dict,
    ) -> dict[str, tuple[float | int, float | int]]:
        keys = set(config_a) | set(config_b)
        out: dict[str, tuple[float | int, float | int]] = {}
        sentinel = object()
        for key in keys:
            a_val = config_a.get(key, sentinel)
            b_val = config_b.get(key, sentinel)
            if a_val != b_val:
                out[key] = (
                    a_val if a_val is not sentinel else None,  # type: ignore[assignment]
                    b_val if b_val is not sentinel else None,  # type: ignore[assignment]
                )
        return out

    def _explain_template(self, ranking: list[RankedTrial]) -> str:
        best = ranking[0].outcome
        if len(ranking) == 1:
            return (
                f"Single trial: solve_time={best.solve_time_s:.2f}s, "
                f"status={best.status}."
            )

        runner_up = ranking[1].outcome
        speedup = (
            runner_up.solve_time_s / max(best.solve_time_s, 1e-9)
            if best.solve_time_s > 0
            else 1.0
        )
        diffs = self.diff_configs(best.config, runner_up.config)
        diff_strs = [f"{k}={v[0]} (vs {v[1]})" for k, v in sorted(diffs.items())]
        diff_part = ", ".join(diff_strs) if diff_strs else "identical params"
        return (
            f"Best config was {speedup:.2f}x faster than runner-up "
            f"({best.solve_time_s:.2f}s vs {runner_up.solve_time_s:.2f}s) "
            f"because {diff_part}."
        )

    def _explain_with_llm(self, ranking: list[RankedTrial]) -> str:
        assert self.llm_client is not None
        top = ranking[: min(3, len(ranking))]
        baseline_outcome = ranking[-1].outcome if len(ranking) > 1 else top[0].outcome

        lines: list[str] = ["Top trials (rank: solve_time, status, params):"]
        for rt in top:
            o = rt.outcome
            params = ", ".join(f"{k}={v}" for k, v in sorted(o.config.items()))
            lines.append(
                f"  #{rt.rank}: {o.solve_time_s:.2f}s, status={o.status}, [{params}]"
            )

        diffs = self.diff_configs(top[0].outcome.config, baseline_outcome.config)
        if diffs:
            lines.append("Best vs baseline param diffs:")
            for k, (a, b) in sorted(diffs.items()):
                lines.append(f"  {k}: best={a}, baseline={b}")

        prompt = (
            "\n".join(lines)
            + "\n\nIn 2-3 sentences, explain why the best MIP solver config "
            "outperformed the others in terms of solver behavior (cuts, presolve, "
            "branching, heuristics)."
        )
        result = self.llm_client.generate(
            prompt,
            system="You are a Gurobi tuning expert. Be concise and technical.",
            max_tokens=200,
            temperature=0.3,
        )
        text = (result or "").strip()
        if not text:
            return self._explain_template(ranking)
        return text


__all__: list[Any] = ["DiffReport", "PerfDiffer", "RankedTrial"]
