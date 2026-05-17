"""Unit tests for PerfDiffer."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from optimaze.agents.llm_client import LLMError
from optimaze.agents.perf_differ import (
    STATUS_ERROR,
    STATUS_INFEASIBLE,
    STATUS_OPTIMAL,
    STATUS_TIME_LIMIT,
    DiffReport,
    PerfDiffer,
    RankedTrial,
)
from optimaze.core.trial_store import TrialOutcome


def _outcome(
    *,
    solve_time_s: float = 1.0,
    status: int = STATUS_OPTIMAL,
    gap: float | None = 0.0,
    bb_nodes: int | None = 100,
    hit_time_limit: bool = False,
    error: str | None = None,
    config: dict | None = None,
) -> TrialOutcome:
    return TrialOutcome(
        trial_id=uuid.uuid4().hex,
        instance_id="miplib/foo",
        config=config or {"Method": 2, "MIPFocus": 1, "Heuristics": 0.25},
        config_hash="cfg-" + uuid.uuid4().hex[:8],
        solve_time_s=solve_time_s,
        objective=100.0,
        gap=gap,
        bb_nodes=bb_nodes,
        status=status,
        hit_time_limit=hit_time_limit,
        error=error,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=solve_time_s + 0.1,
        log_path=None,
        rationale=None,
    )


class _FixedLLM:
    name = "fixed"
    supports_soft_prefix = False

    def __init__(self, text: str = "LLM rationale here.") -> None:
        self.text = text
        self.calls: list[str] = []

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        soft_prefix_path: Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        self.calls.append(prompt)
        return self.text


class _RaisingLLM:
    name = "raising"
    supports_soft_prefix = False

    def generate(self, prompt: str, **_: Any) -> str:
        raise LLMError("boom")


# ---------- compute_reward ----------


def test_compute_reward_baseline_optimal_faster() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=10.0)
    trial = _outcome(solve_time_s=2.0)
    reward = differ.compute_reward(trial, baseline)
    # 10/2 = 5.0, clipped/5 = 1.0
    assert reward == pytest.approx(1.0)


def test_compute_reward_baseline_clipped_above_5x() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=100.0)
    trial = _outcome(solve_time_s=1.0)
    # 100/1 = 100 -> clipped to 5 -> 1.0
    assert differ.compute_reward(trial, baseline) == pytest.approx(1.0)


def test_compute_reward_baseline_slower_trial() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=2.0)
    trial = _outcome(solve_time_s=10.0)
    # 2/10 = 0.2; 0.2/5 = 0.04
    assert differ.compute_reward(trial, baseline) == pytest.approx(0.04)


def test_compute_reward_no_baseline_returns_neutral() -> None:
    differ = PerfDiffer()
    trial = _outcome(solve_time_s=5.0)
    assert differ.compute_reward(trial, None) == pytest.approx(0.2)


def test_compute_reward_error_status_is_zero() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=10.0)
    trial = _outcome(solve_time_s=1.0, status=STATUS_ERROR, error="crash")
    assert differ.compute_reward(trial, baseline) == 0.0


def test_compute_reward_infeasible_is_zero() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=10.0)
    trial = _outcome(solve_time_s=1.0, status=STATUS_INFEASIBLE)
    assert differ.compute_reward(trial, baseline) == 0.0


def test_compute_reward_time_limit_small_gap_scales() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=10.0)
    trial = _outcome(
        solve_time_s=5.0,
        status=STATUS_TIME_LIMIT,
        hit_time_limit=True,
        gap=0.02,
    )
    # raw = 10/5 = 2.0 -> /5 = 0.4 * (1 - 0.02) = 0.392
    reward = differ.compute_reward(trial, baseline)
    assert reward == pytest.approx(0.4 * 0.98)
    assert reward > 0.0


def test_compute_reward_time_limit_huge_gap_is_zero() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=10.0)
    trial = _outcome(
        solve_time_s=5.0,
        status=STATUS_TIME_LIMIT,
        hit_time_limit=True,
        gap=0.5,
    )
    assert differ.compute_reward(trial, baseline) == 0.0


def test_compute_reward_time_limit_gap_one_is_zero() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=10.0)
    trial = _outcome(
        solve_time_s=5.0,
        status=STATUS_TIME_LIMIT,
        hit_time_limit=True,
        gap=1.0,
    )
    assert differ.compute_reward(trial, baseline) == 0.0


# ---------- rank ----------


def test_rank_optimal_beats_time_limit_beats_error() -> None:
    differ = PerfDiffer()
    optimal_slow = _outcome(solve_time_s=20.0, status=STATUS_OPTIMAL)
    optimal_fast = _outcome(solve_time_s=2.0, status=STATUS_OPTIMAL)
    small_gap = _outcome(
        solve_time_s=1.0,
        status=STATUS_TIME_LIMIT,
        hit_time_limit=True,
        gap=0.01,
    )
    large_gap = _outcome(
        solve_time_s=0.5,
        status=STATUS_TIME_LIMIT,
        hit_time_limit=True,
        gap=0.8,
    )
    err = _outcome(solve_time_s=0.1, status=STATUS_ERROR, error="oops")

    report = differ.rank([err, large_gap, small_gap, optimal_slow, optimal_fast])
    order = [rt.outcome for rt in report.ranking]
    assert order[0] is optimal_fast
    assert order[1] is optimal_slow
    assert order[2] is small_gap
    # large_gap and err are both bottom-tier; they sort by solve_time
    bottom_ids = {id(order[3]), id(order[4])}
    assert bottom_ids == {id(large_gap), id(err)}
    assert report.ranking[0].is_best_so_far is True
    assert all(not rt.is_best_so_far for rt in report.ranking[1:])
    assert report.best is optimal_fast


def test_rank_tiebreaker_on_bb_nodes() -> None:
    differ = PerfDiffer()
    a = _outcome(solve_time_s=3.0, bb_nodes=500)
    b = _outcome(solve_time_s=3.0, bb_nodes=100)
    report = differ.rank([a, b])
    assert report.ranking[0].outcome is b
    assert report.ranking[1].outcome is a


def test_rank_empty_raises() -> None:
    differ = PerfDiffer()
    with pytest.raises(ValueError, match="empty"):
        differ.rank([])


def test_rank_fallback_baseline_uses_slowest_optimal() -> None:
    differ = PerfDiffer()
    fast = _outcome(solve_time_s=2.0, status=STATUS_OPTIMAL)
    slow = _outcome(solve_time_s=10.0, status=STATUS_OPTIMAL)
    report = differ.rank([fast, slow])
    # No external baseline -> slowest optimal becomes implicit baseline.
    # Best trial's reward should reflect 10/2 = 5.0 -> 1.0
    best_reward = report.ranking[0].reward
    assert best_reward == pytest.approx(1.0)


def test_rank_improvement_pct_against_baseline() -> None:
    differ = PerfDiffer()
    baseline = _outcome(solve_time_s=10.0)
    trial = _outcome(solve_time_s=4.0)
    report = differ.rank([baseline, trial], baseline=baseline)
    # (10 - 4) / 10 * 100 = 60.0
    assert report.improvement_pct == pytest.approx(60.0)
    assert report.baseline is baseline


def test_rank_no_baseline_improvement_pct_zero() -> None:
    differ = PerfDiffer()
    trial = _outcome(solve_time_s=4.0)
    report = differ.rank([trial])
    assert report.improvement_pct == 0.0


# ---------- diff_configs ----------


def test_diff_configs_identifies_differing_params() -> None:
    differ = PerfDiffer()
    a = {"Method": 2, "MIPFocus": 1, "Cuts": 2}
    b = {"Method": 2, "MIPFocus": 3, "Heuristics": 0.5}
    diff = differ.diff_configs(a, b)
    assert "Method" not in diff
    assert diff["MIPFocus"] == (1, 3)
    assert "Cuts" in diff
    assert "Heuristics" in diff


def test_diff_configs_empty_when_identical() -> None:
    differ = PerfDiffer()
    a = {"Method": 2, "MIPFocus": 1}
    assert differ.diff_configs(a, dict(a)) == {}


# ---------- explain ----------


def test_explain_template_mentions_speedup_multiplier() -> None:
    differ = PerfDiffer()
    fast = _outcome(solve_time_s=2.0, config={"Method": 2, "MIPFocus": 1})
    slow = _outcome(solve_time_s=8.0, config={"Method": 0, "MIPFocus": 1})
    report = differ.rank([fast, slow])
    assert "x faster" in report.explanation
    assert "4.00x" in report.explanation or "4.0" in report.explanation


def test_explain_with_llm_returns_llm_output() -> None:
    llm = _FixedLLM("Cuts=2 reduced LP relaxation tightness, accelerating convergence.")
    differ = PerfDiffer(llm_client=llm)
    fast = _outcome(solve_time_s=2.0, config={"Cuts": 2})
    slow = _outcome(solve_time_s=8.0, config={"Cuts": 0})
    report = differ.rank([fast, slow])
    assert "Cuts=2 reduced" in report.explanation
    assert llm.calls, "LLM should have been called"


def test_explain_with_raising_llm_falls_back_to_template() -> None:
    differ = PerfDiffer(llm_client=_RaisingLLM())
    fast = _outcome(solve_time_s=2.0, config={"Method": 2})
    slow = _outcome(solve_time_s=4.0, config={"Method": 0})
    report = differ.rank([fast, slow])
    assert "x faster" in report.explanation


def test_explain_empty_ranking_returns_string() -> None:
    differ = PerfDiffer()
    assert isinstance(differ.explain([]), str)


def test_diff_report_dataclass_shape() -> None:
    differ = PerfDiffer()
    trial = _outcome(solve_time_s=1.0)
    report = differ.rank([trial])
    assert isinstance(report, DiffReport)
    assert isinstance(report.ranking[0], RankedTrial)
    assert report.ranking[0].rank == 1
