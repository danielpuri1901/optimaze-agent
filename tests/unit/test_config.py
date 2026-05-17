"""Tests for `optimaze.config`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from optimaze.config import OptimazeConfig


def test_defaults() -> None:
    cfg = OptimazeConfig()
    assert cfg.llm_backend == "qwen-local"
    assert cfg.qwen_model_id == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.default_budget_seconds == 600
    assert cfg.default_trial_timeout_seconds == 120
    assert cfg.default_max_trials == 50
    assert cfg.convergence_no_improvement_count == 5
    assert cfg.trial_pool_workers == 4
    assert cfg.seed is None
    assert cfg.output_dir == Path("./optimaze_out")


def test_default_artifact_paths_resolve() -> None:
    cfg = OptimazeConfig()
    assert cfg.soft_prefix_path is not None
    assert cfg.instance_index_path is not None
    assert cfg.trial_outcomes_path is not None
    assert cfg.soft_prefix_path.name == "optimaze_prefix.pt"
    assert cfg.instance_index_path.name == "instance_index.faiss"
    assert cfg.trial_outcomes_path.name == "trial_outcomes.parquet"


def test_artifact_path_helper() -> None:
    p = OptimazeConfig.artifact_path("optimaze_prefix.pt")
    assert isinstance(p, Path)
    assert p.name == "optimaze_prefix.pt"
    assert "artifacts" in p.parts


@pytest.fixture
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key in (
        "OPTIMAZE_LLM_BACKEND",
        "OPTIMAZE_QWEN_MODEL_ID",
        "OPTIMAZE_SOFT_PREFIX_PATH",
        "OPTIMAZE_INSTANCE_INDEX_PATH",
        "OPTIMAZE_TRIAL_OUTCOMES_PATH",
        "OPTIMAZE_DEFAULT_BUDGET_SECONDS",
        "OPTIMAZE_DEFAULT_TRIAL_TIMEOUT_SECONDS",
        "OPTIMAZE_DEFAULT_MAX_TRIALS",
        "OPTIMAZE_CONVERGENCE_NO_IMPROVEMENT_COUNT",
        "OPTIMAZE_TRIAL_POOL_WORKERS",
        "OPTIMAZE_SEED",
        "OPTIMAZE_OUTPUT_DIR",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_from_env_no_overrides(_clean_env: pytest.MonkeyPatch) -> None:
    cfg = OptimazeConfig.from_env()
    assert cfg.llm_backend == "qwen-local"
    assert cfg.default_budget_seconds == 600


def test_from_env_overrides_all(_clean_env: pytest.MonkeyPatch) -> None:
    _clean_env.setenv("OPTIMAZE_LLM_BACKEND", "anthropic")
    _clean_env.setenv("OPTIMAZE_QWEN_MODEL_ID", "Qwen/Qwen2.5-14B-Instruct")
    _clean_env.setenv("OPTIMAZE_SOFT_PREFIX_PATH", "/tmp/prefix.pt")
    _clean_env.setenv("OPTIMAZE_INSTANCE_INDEX_PATH", "/tmp/idx.faiss")
    _clean_env.setenv("OPTIMAZE_TRIAL_OUTCOMES_PATH", "/tmp/out.parquet")
    _clean_env.setenv("OPTIMAZE_DEFAULT_BUDGET_SECONDS", "1200")
    _clean_env.setenv("OPTIMAZE_DEFAULT_TRIAL_TIMEOUT_SECONDS", "300")
    _clean_env.setenv("OPTIMAZE_DEFAULT_MAX_TRIALS", "100")
    _clean_env.setenv("OPTIMAZE_CONVERGENCE_NO_IMPROVEMENT_COUNT", "10")
    _clean_env.setenv("OPTIMAZE_TRIAL_POOL_WORKERS", "8")
    _clean_env.setenv("OPTIMAZE_SEED", "42")
    _clean_env.setenv("OPTIMAZE_OUTPUT_DIR", "/tmp/optimaze_out")

    cfg = OptimazeConfig.from_env()
    assert cfg.llm_backend == "anthropic"
    assert cfg.qwen_model_id == "Qwen/Qwen2.5-14B-Instruct"
    assert cfg.soft_prefix_path == Path("/tmp/prefix.pt")
    assert cfg.instance_index_path == Path("/tmp/idx.faiss")
    assert cfg.trial_outcomes_path == Path("/tmp/out.parquet")
    assert cfg.default_budget_seconds == 1200
    assert cfg.default_trial_timeout_seconds == 300
    assert cfg.default_max_trials == 100
    assert cfg.convergence_no_improvement_count == 10
    assert cfg.trial_pool_workers == 8
    assert cfg.seed == 42
    assert cfg.output_dir == Path("/tmp/optimaze_out")


def test_from_env_partial_override(_clean_env: pytest.MonkeyPatch) -> None:
    _clean_env.setenv("OPTIMAZE_SEED", "7")
    _clean_env.setenv("OPTIMAZE_TRIAL_POOL_WORKERS", "2")
    cfg = OptimazeConfig.from_env()
    assert cfg.seed == 7
    assert cfg.trial_pool_workers == 2
    assert cfg.llm_backend == "qwen-local"


def test_invalid_llm_backend_rejected() -> None:
    with pytest.raises(ValidationError):
        OptimazeConfig(llm_backend="grok")  # type: ignore[arg-type]
