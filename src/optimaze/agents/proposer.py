"""Hybrid bandit + LLM proposer.

A Thompson-sampling bandit over a finite pool of configuration "arms".
The LLM occasionally extends the pool with creative out-of-distribution arms,
gated by a decaying epsilon. The proposer itself is stateless; all mutable
state lives in :class:`ProposerState`, which the orchestrator owns.

Heuristics (a continuous parameter) is treated as discrete in v1: the
``ConfigSpace`` sampler still produces floats, but each unique value seen
becomes its own bandit arm. A GP posterior over the 1-D ``Heuristics``
dimension is a v0.5 problem (see spec section 9).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from optimaze.agents.llm_client import LLMClient, LLMError
from optimaze.core.config_space import ConfigSpace

if TYPE_CHECKING:
    from optimaze.retrieval.instance_index import KNNResult


_LLM_SYSTEM_PROMPT = (
    "You are an expert Gurobi tuning specialist. Output ONLY a JSON object with "
    'fields: {"params": {<param>: <value>, ...}, "rationale": <string>}. '
    "No prose, no markdown fences."
)


@dataclass
class BanditArm:
    """One arm of the Thompson-sampling bandit."""

    arm_id: str
    config: dict[str, Any]
    alpha: float = 1.0
    beta: float = 1.0
    n_pulls: int = 0
    last_reward: float | None = None
    source: str = "prior"


@dataclass
class ProposerState:
    """Snapshot of bandit state. Owned by the Orchestrator, not the proposer."""

    arms: dict[str, BanditArm] = field(default_factory=dict)
    trials_so_far: int = 0
    instance_features: dict[str, Any] = field(default_factory=dict)
    instance_id: str = ""
    similar_instances: list[KNNResult] = field(default_factory=list)


@dataclass
class Proposal:
    """The proposer's output for one round."""

    config: dict[str, Any]
    rationale: str
    arm_id: str
    source: str


class BanditProposer:
    """Hybrid Thompson-sampling + LLM config proposer.

    The proposer is a stateless functor. All mutable state — arms, trial counts,
    instance context — lives in :class:`ProposerState`. The orchestrator owns the
    state object and passes it through ``propose`` / ``update``.

    LLM exploration probability decays geometrically:
    ``epsilon = epsilon_start * epsilon_decay ** trials_so_far``.
    """

    def __init__(
        self,
        config_space: ConfigSpace,
        llm_client: LLMClient | None = None,
        epsilon_start: float = 0.3,
        epsilon_decay: float = 0.95,
        rng: np.random.Generator | None = None,
        max_arms: int = 64,
    ) -> None:
        self.config_space = config_space
        self.llm_client = llm_client
        self.epsilon_start = epsilon_start
        self.epsilon_decay = epsilon_decay
        self.rng = rng if rng is not None else np.random.default_rng()
        self.max_arms = max_arms

    # ---- public API ---------------------------------------------------------

    def initialize_state(
        self,
        instance_id: str,
        instance_features: dict[str, Any],
        similar_instances: list[KNNResult],
        prior_configs: list[dict[str, Any]],
    ) -> ProposerState:
        """Seed the arm pool with default + priors + a few random samples."""
        state = ProposerState(
            arms={},
            trials_so_far=0,
            instance_features=dict(instance_features),
            instance_id=instance_id,
            similar_instances=list(similar_instances),
        )

        default_cfg = self.config_space.default()
        self._add_arm(state, default_cfg, source="default", alpha_boost=0.0)

        for cfg in prior_configs:
            if len(state.arms) >= self.max_arms:
                break
            self._add_arm(state, cfg, source="prior", alpha_boost=0.5)

        # A small handful of random arms ensures the bandit isn't trapped in
        # whatever the priors recommend when the priors are weak.
        n_random = min(3, max(0, self.max_arms - len(state.arms)))
        for _ in range(n_random):
            cfg = self.config_space.sample(self.rng)
            self._add_arm(state, cfg, source="prior", alpha_boost=0.0)

        return state

    def propose(self, state: ProposerState) -> Proposal:
        """Pick the next config: default first, then LLM-or-Thompson."""
        if state.trials_so_far == 0:
            arm = self._get_or_create_default_arm(state)
            return Proposal(
                config=dict(arm.config),
                rationale="Baseline: Gurobi default config (always tried first).",
                arm_id=arm.arm_id,
                source="default",
            )

        epsilon = self.epsilon_start * (self.epsilon_decay**state.trials_so_far)
        use_llm = (
            self.llm_client is not None
            and float(self.rng.random()) < epsilon
        )

        if use_llm:
            try:
                cfg, rationale = self._llm_propose_config(state)
            except LLMError:
                cfg, rationale = self._fallback_perturb_best(
                    state, reason="LLM error, perturbed best"
                )
            arm = self._add_arm(state, cfg, source="llm", alpha_boost=0.0)
            return Proposal(
                config=dict(arm.config),
                rationale=rationale,
                arm_id=arm.arm_id,
                source=arm.source,
            )

        arm = self._thompson_sample(state)
        return Proposal(
            config=dict(arm.config),
            rationale=(
                f"Thompson sample: arm pulled {arm.n_pulls}x, "
                f"posterior Beta(α={arm.alpha:.2f}, β={arm.beta:.2f})."
            ),
            arm_id=arm.arm_id,
            source="bandit_sample" if arm.source != "default" else arm.source,
        )

    def update(self, state: ProposerState, arm_id: str, reward: float) -> None:
        """Apply a reward in [0, 1] to ``arm_id`` and advance the trial counter."""
        if arm_id not in state.arms:
            raise KeyError(f"Unknown arm_id: {arm_id}")
        r = float(np.clip(reward, 0.0, 1.0))
        arm = state.arms[arm_id]
        arm.alpha += r
        arm.beta += 1.0 - r
        arm.n_pulls += 1
        arm.last_reward = r
        state.trials_so_far += 1

    # ---- internals ----------------------------------------------------------

    def _compute_arm_id(self, config: dict[str, Any]) -> str:
        return self.config_space.serialize(config)

    def _get_or_create_default_arm(self, state: ProposerState) -> BanditArm:
        default_cfg = self.config_space.default()
        arm_id = self._compute_arm_id(default_cfg)
        if arm_id in state.arms:
            return state.arms[arm_id]
        return self._add_arm(state, default_cfg, source="default", alpha_boost=0.0)

    def _add_arm(
        self,
        state: ProposerState,
        config: dict[str, Any],
        *,
        source: str,
        alpha_boost: float,
    ) -> BanditArm:
        arm_id = self._compute_arm_id(config)
        if arm_id in state.arms:
            return state.arms[arm_id]

        if len(state.arms) >= self.max_arms:
            self._evict_one(state)

        arm = BanditArm(
            arm_id=arm_id,
            config=dict(config),
            alpha=1.0 + alpha_boost,
            beta=1.0,
            n_pulls=0,
            last_reward=None,
            source=source,
        )
        state.arms[arm_id] = arm
        return arm

    def _evict_one(self, state: ProposerState) -> None:
        # Only consider arms pulled <3 times — anything more is "earned".
        # Among those, drop the lowest posterior mean α/(α+β).
        evictable = [
            arm
            for arm in state.arms.values()
            if arm.n_pulls < 3 and arm.source != "default"
        ]
        if not evictable:
            return
        worst = min(evictable, key=lambda a: a.alpha / (a.alpha + a.beta))
        del state.arms[worst.arm_id]

    def _thompson_sample(self, state: ProposerState) -> BanditArm:
        arms = list(state.arms.values())
        if not arms:
            cfg = self.config_space.sample(self.rng)
            return self._add_arm(state, cfg, source="bandit_sample", alpha_boost=0.0)
        draws = np.array(
            [float(self.rng.beta(a.alpha, a.beta)) for a in arms],
            dtype=float,
        )
        return arms[int(np.argmax(draws))]

    def _best_arm(self, state: ProposerState) -> BanditArm | None:
        arms = list(state.arms.values())
        if not arms:
            return None
        return max(arms, key=lambda a: a.alpha / (a.alpha + a.beta))

    def _fallback_perturb_best(
        self, state: ProposerState, *, reason: str
    ) -> tuple[dict[str, Any], str]:
        best = self._best_arm(state)
        base_cfg = best.config if best is not None else self.config_space.default()
        cfg = self.config_space.nearby(base_cfg, self.rng)
        return cfg, reason

    def _llm_propose_config(
        self, state: ProposerState
    ) -> tuple[dict[str, Any], str]:
        assert self.llm_client is not None
        prompt = self._build_llm_prompt(state)
        try:
            raw = self.llm_client.generate(
                prompt,
                system=_LLM_SYSTEM_PROMPT,
                max_tokens=512,
                temperature=0.7,
            )
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"LLM generation failed: {exc}") from exc

        parsed = self._parse_llm_output(raw)
        if parsed is None:
            cfg, _ = self._fallback_perturb_best(
                state, reason="LLM output unparseable, perturbed best"
            )
            return cfg, "LLM output unparseable, perturbed best"

        cfg_raw, rationale = parsed
        cfg = self._coerce_config(cfg_raw)
        if cfg is None:
            cfg, _ = self._fallback_perturb_best(
                state, reason="LLM output unparseable, perturbed best"
            )
            return cfg, "LLM output unparseable, perturbed best"

        return cfg, rationale or "LLM proposal."

    def _build_llm_prompt(self, state: ProposerState) -> str:
        param_defs = [
            {
                "name": p.name,
                "kind": p.kind,
                "low": p.low,
                "high": p.high,
                "default": p.default,
                "description": p.description,
            }
            for p in self.config_space
        ]
        neighbors = [
            {
                "instance_id": n.instance_id,
                "distance": float(n.distance),
                "tier": getattr(n.entry, "tier", None),
            }
            for n in state.similar_instances[:5]
        ]
        top3 = sorted(
            state.arms.values(),
            key=lambda a: a.alpha / (a.alpha + a.beta),
            reverse=True,
        )[:3]
        top3_payload = [
            {
                "config": a.config,
                "mean_reward": a.alpha / (a.alpha + a.beta),
                "n_pulls": a.n_pulls,
            }
            for a in top3
        ]
        payload = {
            "features": state.instance_features,
            "neighbors": neighbors,
            "top3_arms": top3_payload,
            "param_defs": param_defs,
        }
        return (
            "Propose ONE Gurobi parameter config likely to outperform the current "
            "top-3 arms.\n"
            f"Context:\n{json.dumps(payload, default=str)}"
        )

    @staticmethod
    def _parse_llm_output(raw: str) -> tuple[dict[str, Any], str] | None:
        if not raw:
            return None
        text = raw.strip()
        # Strip common markdown fences if present.
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```\s*$", "", text)
            text = text.strip()
        # Extract the first balanced-looking JSON object.
        candidates: list[str] = [text]
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last != -1 and last > first:
            candidates.append(text[first : last + 1])
        for candidate in candidates:
            try:
                obj = json.loads(candidate)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(obj, dict):
                continue
            params = obj.get("params")
            if not isinstance(params, dict):
                continue
            rationale = obj.get("rationale", "")
            if not isinstance(rationale, str):
                rationale = str(rationale)
            return params, rationale
        return None

    def _coerce_config(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        out: dict[str, Any] = {}
        defs_by_name = {p.name: p for p in self.config_space}
        for p in self.config_space:
            value = raw.get(p.name, p.default)
            try:
                fvalue = float(value)
            except (TypeError, ValueError):
                return None
            if p.kind == "int":
                clipped = int(round(fvalue))
                clipped = max(int(p.low), min(int(p.high), clipped))
                out[p.name] = clipped
            else:
                clipped = float(np.clip(fvalue, p.low, p.high))
                out[p.name] = clipped
        # Defensive: if LLM smuggled in unknown keys, drop them silently.
        for key in raw:
            if key not in defs_by_name:
                continue
        return out


__all__ = [
    "BanditArm",
    "BanditProposer",
    "Proposal",
    "ProposerState",
]
