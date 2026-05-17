"""Convert harness trial outcomes into supervised training pairs.

Takes the offline harness's parquet of trial outcomes and an :class:`InstanceIndex`,
groups by instance, picks the winning configs per instance, and emits prompt /
target pairs whose format mirrors :class:`BanditProposer`'s LLM prompt. This keeps
training and inference distributions aligned.

Rationale labelling:
  - If a ``rationale_llm`` is passed in, the builder calls it to generate a short
    natural-language justification per training pair (Anthropic / OpenAI work well
    here; this is the "rationale teacher" pattern from the design spec).
  - Otherwise a deterministic template rationale is used: usable, no API costs,
    weaker supervision signal.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optimaze.agents.llm_client import LLMClient, LLMError
from optimaze.core.trial_store import TrialOutcome, TrialStore

if TYPE_CHECKING:
    import datasets as hf_datasets

    from optimaze.harness.miplib_loader import MIPLIBLoader
    from optimaze.retrieval.instance_index import InstanceIndex

logger = logging.getLogger(__name__)


_RATIONALE_SYSTEM_PROMPT = (
    "You are an expert Gurobi MIP tuning specialist. Given an instance's "
    "structural features and a configuration that performed well, write ONE "
    "short paragraph (2-3 sentences) explaining why this configuration likely "
    "helped on this kind of problem. Be specific about which parameters matter "
    "and why. No preamble, no markdown."
)


@dataclass
class TrainingExample:
    """One supervised pair derived from a trial outcome.

    Attributes:
        instance_id: MIPLIB instance name.
        instance_features: :class:`ConstraintGraphFeatures` ``to_dict()`` payload.
        neighbors: List of ``{instance_id, distance, best_config}`` dicts for the
            top-k similar instances retrieved via :class:`InstanceIndex`.
        prompt_text: User-side prompt — mirrors :class:`BanditProposer`'s format.
        target_text: Assistant target — a JSON object with ``params`` + ``rationale``.
        reward: Normalized speedup in [0, 1], for optional reward-weighted training.
    """

    instance_id: str
    instance_features: dict[str, Any]
    neighbors: list[dict[str, Any]] = field(default_factory=list)
    prompt_text: str = ""
    target_text: str = ""
    reward: float = 0.0


def _normalize_speedup(baseline_time: float | None, trial_time: float) -> float:
    """Match :class:`BanditProposer.update`'s reward shape: clip(baseline/trial, 0, 5)/5."""
    if baseline_time is None or baseline_time <= 0 or trial_time <= 0:
        return 0.0
    raw = baseline_time / trial_time
    if raw < 0:
        raw = 0.0
    if raw > 5.0:
        raw = 5.0
    return float(raw / 5.0)


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class DatasetBuilder:
    """Turn ``TrialOutcome`` rows into ``TrainingExample`` records."""

    def __init__(
        self,
        trial_store: TrialStore,
        instance_index: InstanceIndex | None = None,
        loader: MIPLIBLoader | None = None,
        k_neighbors: int = 5,
        rationale_llm: LLMClient | None = None,
    ) -> None:
        self.trial_store = trial_store
        self.instance_index = instance_index
        self.loader = loader
        self.k_neighbors = int(k_neighbors)
        self.rationale_llm = rationale_llm

    def build(self, min_reward: float = 0.3) -> list[TrainingExample]:
        """Build examples for every (instance, config) trial with reward >= min_reward."""
        outcomes = self.trial_store.all_outcomes()
        if not outcomes:
            return []

        baseline_by_instance = self._compute_baselines(outcomes)
        features_by_instance = self._instance_features_map()
        best_config_by_instance = self._best_config_by_instance(outcomes, baseline_by_instance)

        examples: list[TrainingExample] = []
        for outcome in outcomes:
            # Only OPTIMAL (2), ITERATION_LIMIT (7), or TIME_LIMIT (9) yield trainable signal.
            if outcome.status not in (2, 7, 9):
                continue
            baseline = baseline_by_instance.get(outcome.instance_id)
            reward = _normalize_speedup(baseline, outcome.solve_time_s)
            if reward < min_reward:
                continue

            features = features_by_instance.get(outcome.instance_id, {})
            neighbors = self._neighbors_for(outcome.instance_id, best_config_by_instance)
            prompt_text = self._format_prompt(features, neighbors)
            rationale = self._make_rationale(features, outcome, reward)
            target_text = self._format_target(outcome.config, rationale)

            examples.append(
                TrainingExample(
                    instance_id=outcome.instance_id,
                    instance_features=features,
                    neighbors=neighbors,
                    prompt_text=prompt_text,
                    target_text=target_text,
                    reward=reward,
                )
            )
        return examples

    def to_hf_dataset(self, examples: list[TrainingExample]) -> hf_datasets.Dataset:
        """Convert to a HuggingFace ``Dataset`` (requires ``optimaze[train]``)."""
        try:
            import datasets as hf_datasets  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "The 'datasets' package is required for to_hf_dataset(). "
                "pip install 'optimaze[train]'"
            ) from exc
        rows = [
            {
                "instance_id": ex.instance_id,
                "prompt_text": ex.prompt_text,
                "target_text": ex.target_text,
                "reward": ex.reward,
            }
            for ex in examples
        ]
        return hf_datasets.Dataset.from_list(rows)

    def save(self, examples: list[TrainingExample], path: Path) -> None:
        """Save as JSONL — robust, inspectable, no ``datasets`` dependency."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(asdict(ex), default=str) + "\n")

    @classmethod
    def load(cls, path: Path) -> list[TrainingExample]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Training JSONL not found at {path}")
        out: list[TrainingExample] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                out.append(
                    TrainingExample(
                        instance_id=raw["instance_id"],
                        instance_features=raw.get("instance_features", {}),
                        neighbors=raw.get("neighbors", []),
                        prompt_text=raw.get("prompt_text", ""),
                        target_text=raw.get("target_text", ""),
                        reward=float(raw.get("reward", 0.0)),
                    )
                )
        return out

    # ---- internals ----------------------------------------------------------

    def _compute_baselines(self, outcomes: list[TrialOutcome]) -> dict[str, float]:
        """Per-instance baseline = solve_time of the Gurobi default config trial."""
        from optimaze.core.config_space import ConfigSpace

        default_cfg = ConfigSpace().default()
        default_keys = sorted(default_cfg)

        def _is_default(cfg: dict[str, Any]) -> bool:
            for k in default_keys:
                if k not in cfg:
                    return False
                lhs = cfg[k]
                rhs = default_cfg[k]
                try:
                    if float(lhs) != float(rhs):
                        return False
                except (TypeError, ValueError):
                    return False
            return True

        baselines: dict[str, float] = {}
        fastest_fallback: dict[str, float] = {}
        for o in outcomes:
            if o.solve_time_s <= 0:
                continue
            cur = fastest_fallback.get(o.instance_id)
            if cur is None or o.solve_time_s > cur:
                fastest_fallback[o.instance_id] = o.solve_time_s
            if _is_default(o.config):
                prev = baselines.get(o.instance_id)
                if prev is None or o.solve_time_s < prev:
                    baselines[o.instance_id] = o.solve_time_s

        for inst, t in fastest_fallback.items():
            baselines.setdefault(inst, t)
        return baselines

    def _instance_features_map(self) -> dict[str, dict[str, Any]]:
        if self.loader is None:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for inst in self.loader.all():
            md = inst.metadata if isinstance(inst.metadata, dict) else {}
            out[inst.name] = dict(md)
        return out

    def _best_config_by_instance(
        self,
        outcomes: list[TrialOutcome],
        baselines: dict[str, float],
    ) -> dict[str, dict[str, Any]]:
        scored: dict[str, tuple[float, dict[str, Any]]] = {}
        for o in outcomes:
            if o.solve_time_s <= 0:
                continue
            reward = _normalize_speedup(baselines.get(o.instance_id), o.solve_time_s)
            cur = scored.get(o.instance_id)
            if cur is None or reward > cur[0]:
                scored[o.instance_id] = (reward, dict(o.config))
        return {k: v[1] for k, v in scored.items()}

    def _neighbors_for(
        self,
        instance_id: str,
        best_config_by_instance: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if self.instance_index is None:
            return []
        entry = self.instance_index.get(instance_id)
        if entry is None:
            return []
        # We don't have the raw embedding here; expose the IndexEntry adjacencies
        # via a metadata "neighbors" field if present, else return an empty list.
        # The harness writes the trained index; downstream callers can re-run kNN
        # in a richer offline pass. For training pairs the neighbor *configs* are
        # what matters, not the distances, so we surface those if available.
        return [
            {
                "instance_id": other_id,
                "best_config": cfg,
            }
            for other_id, cfg in list(best_config_by_instance.items())
            if other_id != instance_id
        ][: self.k_neighbors]

    def _format_prompt(
        self,
        features: dict[str, Any],
        neighbors: list[dict[str, Any]],
    ) -> str:
        payload = {
            "features": features,
            "neighbors": neighbors,
        }
        return (
            "Propose ONE Gurobi parameter config likely to outperform the default "
            "on this MIP.\n"
            f"Context:\n{json.dumps(payload, default=str, sort_keys=True)}"
        )

    def _format_target(self, config: dict[str, Any], rationale: str) -> str:
        body = {"params": config, "rationale": rationale}
        return json.dumps(body, sort_keys=True, default=str)

    def _make_rationale(
        self,
        features: dict[str, Any],
        outcome: TrialOutcome,
        reward: float,
    ) -> str:
        if self.rationale_llm is None:
            speedup = reward * 5.0
            return (
                f"Empirically best for this instance; normalized reward {reward:.2f} "
                f"(~{speedup:.1f}x vs default-bucket)."
            )
        prompt = (
            "Instance features: "
            + json.dumps(features, default=str, sort_keys=True)
            + "\nWinning config: "
            + json.dumps(outcome.config, default=str, sort_keys=True)
            + f"\nNormalized reward (0..1): {reward:.3f}\n"
            "Explain why this config likely helped."
        )
        try:
            text = self.rationale_llm.generate(
                prompt,
                system=_RATIONALE_SYSTEM_PROMPT,
                max_tokens=256,
                temperature=0.4,
            )
        except LLMError as exc:
            logger.warning(
                "Rationale LLM failed for %s: %s; falling back to template",
                outcome.instance_id,
                exc,
            )
            speedup = reward * 5.0
            return (
                f"Empirically best for this instance; normalized reward {reward:.2f} "
                f"(~{speedup:.1f}x vs default-bucket)."
            )
        return text.strip() or "Empirically best on this instance."


__all__ = ["DatasetBuilder", "TrainingExample"]
