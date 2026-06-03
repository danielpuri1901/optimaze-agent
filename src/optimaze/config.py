"""User-facing configuration for the optimaze package."""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

LLMBackend = Literal["qwen-local", "anthropic", "openai"]

_ARTIFACT_PREFIX = "optimaze_prefix.pt"
_ARTIFACT_INDEX = "instance_index.faiss"
_ARTIFACT_OUTCOMES = "trial_outcomes.parquet"
_ARTIFACT_NORMALIZER = "instance_normalizer.npz"


def _packaged_artifact(name: str) -> Path:
    """Resolve a file living under `optimaze/artifacts/` inside the installed package."""
    # `as_file` keeps zip-imported wheels working; we materialize the path eagerly because
    # callers may stash it for later subprocess use.
    with resources.as_file(resources.files("optimaze.artifacts").joinpath(name)) as p:
        return Path(p)


class OptimazeConfig(BaseModel):
    """Top-level configuration for an optimaze run."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=False)

    llm_backend: LLMBackend = "qwen-local"
    qwen_model_id: str = "Qwen/Qwen2.5-7B-Instruct"

    soft_prefix_path: Path | None = Field(default=None)
    instance_index_path: Path | None = Field(default=None)
    trial_outcomes_path: Path | None = Field(default=None)
    normalizer_path: Path | None = Field(default=None)

    default_budget_seconds: int = 600
    default_trial_timeout_seconds: int = 120
    default_max_trials: int = 50
    convergence_no_improvement_count: int = 5
    trial_pool_workers: int = 4
    seed: int | None = None
    output_dir: Path = Path("./optimaze_out")

    def model_post_init(self, __context: object) -> None:
        if self.soft_prefix_path is None:
            self.soft_prefix_path = self.artifact_path(_ARTIFACT_PREFIX)
        if self.instance_index_path is None:
            self.instance_index_path = self.artifact_path(_ARTIFACT_INDEX)
        if self.trial_outcomes_path is None:
            self.trial_outcomes_path = self.artifact_path(_ARTIFACT_OUTCOMES)
        if self.normalizer_path is None:
            self.normalizer_path = self.artifact_path(_ARTIFACT_NORMALIZER)

    @staticmethod
    def artifact_path(name: str) -> Path:
        """Return the on-disk path for a packaged artifact by file name."""
        return _packaged_artifact(name)

    @classmethod
    def from_env(cls) -> OptimazeConfig:
        """Build a config, overriding any field from `OPTIMAZE_*` env vars."""
        env = os.environ
        kwargs: dict[str, object] = {}

        if v := env.get("OPTIMAZE_LLM_BACKEND"):
            kwargs["llm_backend"] = v
        if v := env.get("OPTIMAZE_QWEN_MODEL_ID"):
            kwargs["qwen_model_id"] = v
        if v := env.get("OPTIMAZE_SOFT_PREFIX_PATH"):
            kwargs["soft_prefix_path"] = Path(v)
        if v := env.get("OPTIMAZE_INSTANCE_INDEX_PATH"):
            kwargs["instance_index_path"] = Path(v)
        if v := env.get("OPTIMAZE_NORMALIZER_PATH"):
            kwargs["normalizer_path"] = Path(v)
        if v := env.get("OPTIMAZE_TRIAL_OUTCOMES_PATH"):
            kwargs["trial_outcomes_path"] = Path(v)
        if v := env.get("OPTIMAZE_DEFAULT_BUDGET_SECONDS"):
            kwargs["default_budget_seconds"] = int(v)
        if v := env.get("OPTIMAZE_DEFAULT_TRIAL_TIMEOUT_SECONDS"):
            kwargs["default_trial_timeout_seconds"] = int(v)
        if v := env.get("OPTIMAZE_DEFAULT_MAX_TRIALS"):
            kwargs["default_max_trials"] = int(v)
        if v := env.get("OPTIMAZE_CONVERGENCE_NO_IMPROVEMENT_COUNT"):
            kwargs["convergence_no_improvement_count"] = int(v)
        if v := env.get("OPTIMAZE_TRIAL_POOL_WORKERS"):
            kwargs["trial_pool_workers"] = int(v)
        if v := env.get("OPTIMAZE_SEED"):
            kwargs["seed"] = int(v)
        if v := env.get("OPTIMAZE_OUTPUT_DIR"):
            kwargs["output_dir"] = Path(v)

        return cls(**kwargs)
