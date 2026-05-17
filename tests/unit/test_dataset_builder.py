"""Unit tests for ``optimaze.training.dataset_builder``."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from optimaze.core.config_space import ConfigSpace
from optimaze.core.trial_store import TrialOutcome, TrialStore
from optimaze.training.dataset_builder import DatasetBuilder


def _outcome(
    *,
    instance_id: str,
    config: dict[str, Any],
    solve_time_s: float,
    status: int = 2,
) -> TrialOutcome:
    return TrialOutcome(
        trial_id=uuid.uuid4().hex,
        instance_id=instance_id,
        config=config,
        config_hash=uuid.uuid4().hex[:8],
        solve_time_s=solve_time_s,
        objective=10.0,
        gap=0.0,
        bb_nodes=1,
        status=status,
        hit_time_limit=False,
        error=None,
        started_at=datetime.now(timezone.utc),
        duration_wall_s=solve_time_s + 0.1,
        log_path=None,
        rationale=None,
    )


def _default_cfg() -> dict[str, Any]:
    return ConfigSpace().default()


def _fast_cfg() -> dict[str, Any]:
    cfg = _default_cfg()
    cfg["MIPFocus"] = 1
    cfg["Cuts"] = 2
    return cfg


def test_build_filters_by_min_reward() -> None:
    store = TrialStore(path=None)
    # Default baseline takes 10s.
    store.record(_outcome(instance_id="inst-A", config=_default_cfg(), solve_time_s=10.0))
    # Fast trial 2x faster than default → reward = 2/5 = 0.4.
    store.record(_outcome(instance_id="inst-A", config=_fast_cfg(), solve_time_s=5.0))
    # Slow trial 1x = reward 0.2.
    slow_cfg = _default_cfg()
    slow_cfg["MIPFocus"] = 3
    store.record(_outcome(instance_id="inst-A", config=slow_cfg, solve_time_s=10.0))

    builder = DatasetBuilder(trial_store=store, k_neighbors=2)
    examples = builder.build(min_reward=0.3)

    # Default (reward = 0.4, since baseline=fastest fallback hits itself) + fast (0.4).
    # Slow trial (reward=0.2) is excluded.
    assert all(ex.reward >= 0.3 for ex in examples)
    assert all(ex.instance_id == "inst-A" for ex in examples)
    assert len(examples) >= 1


def test_examples_have_prompt_target_reward() -> None:
    store = TrialStore(path=None)
    store.record(_outcome(instance_id="inst-X", config=_default_cfg(), solve_time_s=4.0))
    store.record(_outcome(instance_id="inst-X", config=_fast_cfg(), solve_time_s=1.0))

    builder = DatasetBuilder(trial_store=store)
    examples = builder.build(min_reward=0.1)

    assert examples, "expected at least one training example"
    for ex in examples:
        assert ex.prompt_text.startswith("Propose ONE Gurobi parameter config")
        # Target must be parseable JSON with params + rationale.
        target = json.loads(ex.target_text)
        assert "params" in target
        assert "rationale" in target
        assert isinstance(target["rationale"], str) and target["rationale"]
        assert 0.0 <= ex.reward <= 1.0


def test_save_load_round_trip_jsonl(tmp_path: Path) -> None:
    store = TrialStore(path=None)
    store.record(_outcome(instance_id="inst-Y", config=_default_cfg(), solve_time_s=2.0))
    store.record(_outcome(instance_id="inst-Y", config=_fast_cfg(), solve_time_s=1.0))

    builder = DatasetBuilder(trial_store=store)
    examples = builder.build(min_reward=0.0)
    out = tmp_path / "data.jsonl"
    builder.save(examples, out)

    restored = DatasetBuilder.load(out)
    assert len(restored) == len(examples)
    for orig, got in zip(examples, restored, strict=True):
        assert orig.instance_id == got.instance_id
        assert orig.prompt_text == got.prompt_text
        assert orig.target_text == got.target_text
        assert orig.reward == pytest.approx(got.reward)


def test_load_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        DatasetBuilder.load(tmp_path / "nope.jsonl")


def test_build_with_empty_store() -> None:
    builder = DatasetBuilder(trial_store=TrialStore(path=None))
    assert builder.build() == []


def test_rationale_llm_called_when_provided() -> None:
    calls: list[str] = []

    class _FakeLLM:
        name = "fake"
        supports_soft_prefix = False

        def generate(self, prompt: str, **_: Any) -> str:
            calls.append(prompt)
            return "Cuts=2 helps because the instance has loose LP relaxation."

    store = TrialStore(path=None)
    store.record(_outcome(instance_id="inst-Z", config=_default_cfg(), solve_time_s=4.0))
    store.record(_outcome(instance_id="inst-Z", config=_fast_cfg(), solve_time_s=1.0))

    builder = DatasetBuilder(trial_store=store, rationale_llm=_FakeLLM())
    examples = builder.build(min_reward=0.1)
    assert calls, "rationale LLM should have been invoked"
    targets = [json.loads(ex.target_text)["rationale"] for ex in examples]
    assert any("Cuts=2" in t for t in targets)


def test_to_hf_dataset_columns() -> None:
    pytest.importorskip("datasets")
    store = TrialStore(path=None)
    store.record(_outcome(instance_id="inst-H", config=_default_cfg(), solve_time_s=2.0))
    store.record(_outcome(instance_id="inst-H", config=_fast_cfg(), solve_time_s=1.0))
    builder = DatasetBuilder(trial_store=store)
    examples = builder.build(min_reward=0.0)
    ds = builder.to_hf_dataset(examples)
    assert set(ds.column_names) >= {"prompt_text", "target_text", "reward"}
    assert len(ds) == len(examples)
