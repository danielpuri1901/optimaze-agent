"""Unit tests for ``optimaze.agents.proposer``.

These tests use a mock ``LLMClient`` and a stub ``KNNResult`` / ``IndexEntry``
so they don't depend on ``optimaze.retrieval.instance_index`` (built in parallel).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from optimaze.agents.llm_client import LLMError
from optimaze.agents.proposer import BanditProposer, Proposal, ProposerState
from optimaze.core.config_space import ConfigSpace

# ---------------------------------------------------------------------------
# Stubs (mirror the in-progress instance_index interface)
# ---------------------------------------------------------------------------


@dataclass
class _StubIndexEntry:
    instance_id: str
    tier: str = "dev"
    metadata: dict[str, Any] | None = None


@dataclass
class _StubKNNResult:
    instance_id: str
    distance: float
    entry: _StubIndexEntry


class _MockLLM:
    """Records calls and returns a scripted response."""

    name = "mock"
    supports_soft_prefix = False

    def __init__(self, response: str | Exception = "{}") -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        soft_prefix_path: Any = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        self.calls.append({"prompt": prompt, "system": system})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cs() -> ConfigSpace:
    return ConfigSpace()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


def _empty_state(cs: ConfigSpace, proposer: BanditProposer) -> ProposerState:
    return proposer.initialize_state(
        instance_id="inst-a",
        instance_features={"n_vars": 100, "n_constrs": 50},
        similar_instances=[],
        prior_configs=[],
    )


def _valid_llm_response(cs: ConfigSpace) -> str:
    params = {p.name: p.default for p in cs}
    params["MIPFocus"] = 2
    params["Cuts"] = 2
    return json.dumps({"params": params, "rationale": "Push cuts and feasibility."})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_first_proposal_is_default(cs: ConfigSpace, rng: np.random.Generator) -> None:
    proposer = BanditProposer(cs, rng=rng)
    state = _empty_state(cs, proposer)
    prop = proposer.propose(state)
    assert isinstance(prop, Proposal)
    assert prop.source == "default"
    assert prop.config == cs.default()


def test_update_adjusts_alpha_beta(cs: ConfigSpace, rng: np.random.Generator) -> None:
    proposer = BanditProposer(cs, rng=rng)
    state = _empty_state(cs, proposer)
    prop = proposer.propose(state)
    proposer.update(state, prop.arm_id, reward=0.75)
    arm = state.arms[prop.arm_id]
    assert arm.alpha == pytest.approx(1.75)
    assert arm.beta == pytest.approx(1.25)
    assert arm.n_pulls == 1
    assert arm.last_reward == pytest.approx(0.75)
    assert state.trials_so_far == 1


def test_update_unknown_arm_raises(cs: ConfigSpace, rng: np.random.Generator) -> None:
    proposer = BanditProposer(cs, rng=rng)
    state = _empty_state(cs, proposer)
    with pytest.raises(KeyError):
        proposer.update(state, "nope", reward=0.5)


def test_thompson_kicks_in_after_first_trial(
    cs: ConfigSpace, rng: np.random.Generator
) -> None:
    proposer = BanditProposer(
        cs, llm_client=None, epsilon_start=0.0, rng=rng
    )
    state = _empty_state(cs, proposer)
    prop1 = proposer.propose(state)
    proposer.update(state, prop1.arm_id, reward=0.5)
    prop2 = proposer.propose(state)
    assert prop2.source in {"bandit_sample", "default"}
    assert prop2.arm_id in state.arms


def test_llm_path_with_valid_json(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(0)
    llm = _MockLLM(response=_valid_llm_response(cs))
    proposer = BanditProposer(
        cs, llm_client=llm, epsilon_start=1.0, epsilon_decay=1.0, rng=rng
    )
    state = _empty_state(cs, proposer)
    first = proposer.propose(state)
    proposer.update(state, first.arm_id, reward=0.5)
    prop = proposer.propose(state)
    assert prop.source == "llm"
    assert len(llm.calls) == 1
    assert prop.config["MIPFocus"] == 2
    assert prop.config["Cuts"] == 2


def test_llm_garbage_falls_back_to_perturbation(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(1)
    llm = _MockLLM(response="not json at all, sorry")
    proposer = BanditProposer(
        cs, llm_client=llm, epsilon_start=1.0, epsilon_decay=1.0, rng=rng
    )
    state = _empty_state(cs, proposer)
    first = proposer.propose(state)
    proposer.update(state, first.arm_id, reward=0.4)
    prop = proposer.propose(state)
    assert "unparseable" in prop.rationale.lower()
    assert cs.is_valid(prop.config)


def test_llm_exception_falls_back(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(2)
    llm = _MockLLM(response=LLMError("boom"))
    proposer = BanditProposer(
        cs, llm_client=llm, epsilon_start=1.0, epsilon_decay=1.0, rng=rng
    )
    state = _empty_state(cs, proposer)
    first = proposer.propose(state)
    proposer.update(state, first.arm_id, reward=0.3)
    prop = proposer.propose(state)
    # Falls back via perturbation; reuse-of-existing-arm is acceptable too.
    assert cs.is_valid(prop.config)
    assert "perturbed" in prop.rationale.lower()


def test_llm_json_with_markdown_fence(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(3)
    inner = _valid_llm_response(cs)
    fenced = f"```json\n{inner}\n```"
    llm = _MockLLM(response=fenced)
    proposer = BanditProposer(
        cs, llm_client=llm, epsilon_start=1.0, epsilon_decay=1.0, rng=rng
    )
    state = _empty_state(cs, proposer)
    first = proposer.propose(state)
    proposer.update(state, first.arm_id, reward=0.5)
    prop = proposer.propose(state)
    assert prop.source == "llm"
    assert prop.config["MIPFocus"] == 2


def test_arm_cap_evicts_worst(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(7)
    proposer = BanditProposer(cs, rng=rng, max_arms=5)
    state = proposer.initialize_state(
        instance_id="i",
        instance_features={},
        similar_instances=[],
        prior_configs=[],
    )
    assert len(state.arms) <= 5

    # Seed a high-reward arm so it can't be evicted by mean.
    seed_arm = next(iter(state.arms.values()))
    seed_arm.alpha = 50.0
    seed_arm.beta = 1.0
    seed_arm.n_pulls = 10

    # Force eviction by adding many random arms (low mean by default 1/(1+1)=0.5).
    for i in range(20):
        # Make every config unique by overriding one int param via a fresh sample.
        cfg = cs.sample(rng)
        cfg["MIPFocus"] = i % 4
        cfg["Cuts"] = (i // 4) % 5 - 1
        proposer._add_arm(state, cfg, source="llm", alpha_boost=0.0)

    assert len(state.arms) <= 5
    # The protected high-reward arm survived.
    assert seed_arm.arm_id in state.arms


def test_reproducibility_same_seed(cs: ConfigSpace) -> None:
    def run() -> list[str]:
        rng = np.random.default_rng(123)
        llm = _MockLLM(response=_valid_llm_response(cs))
        proposer = BanditProposer(
            cs, llm_client=llm, epsilon_start=0.5, epsilon_decay=0.9, rng=rng
        )
        state = proposer.initialize_state(
            instance_id="rep",
            instance_features={"n": 1},
            similar_instances=[],
            prior_configs=[
                {**cs.default(), "MIPFocus": 1},
                {**cs.default(), "Cuts": 2},
            ],
        )
        arm_ids: list[str] = []
        for _ in range(6):
            prop = proposer.propose(state)
            arm_ids.append(prop.arm_id)
            proposer.update(state, prop.arm_id, reward=0.5)
        return arm_ids

    assert run() == run()


def test_beta_sampling_favours_strong_arm(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(99)
    proposer = BanditProposer(cs, rng=rng)
    state = ProposerState(
        arms={},
        trials_so_far=1,
        instance_features={},
        instance_id="x",
        similar_instances=[],
    )
    strong_cfg = cs.default()
    weak_cfg = {**cs.default(), "MIPFocus": 2}
    strong = proposer._add_arm(state, strong_cfg, source="prior", alpha_boost=0.0)
    weak = proposer._add_arm(state, weak_cfg, source="prior", alpha_boost=0.0)
    strong.alpha, strong.beta = 10.0, 1.0
    weak.alpha, weak.beta = 1.0, 10.0

    strong_wins = 0
    for _ in range(200):
        picked = proposer._thompson_sample(state)
        if picked.arm_id == strong.arm_id:
            strong_wins += 1
    assert strong_wins > 170  # ~95% expected


def test_initialize_state_includes_default_and_priors(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(0)
    proposer = BanditProposer(cs, rng=rng, max_arms=64)
    priors = [
        {**cs.default(), "MIPFocus": 1},
        {**cs.default(), "Cuts": 2},
        {**cs.default(), "Presolve": 2},
    ]
    state = proposer.initialize_state(
        instance_id="i",
        instance_features={"n": 1},
        similar_instances=[
            _StubKNNResult("nb1", 0.1, _StubIndexEntry("nb1")),
        ],
        prior_configs=priors,
    )
    default_id = cs.serialize(cs.default())
    assert default_id in state.arms
    assert state.arms[default_id].source == "default"

    prior_arms = [a for a in state.arms.values() if a.source == "prior"]
    # Each prior config must be present and have the alpha boost.
    for cfg in priors:
        assert cs.serialize(cfg) in state.arms
    for arm in prior_arms:
        assert arm.alpha >= 1.0
    assert len(state.arms) <= proposer.max_arms


def test_initialize_state_respects_max_arms(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(0)
    proposer = BanditProposer(cs, rng=rng, max_arms=4)
    priors = [
        {**cs.default(), "MIPFocus": i % 4, "Cuts": i % 4} for i in range(10)
    ]
    state = proposer.initialize_state(
        instance_id="i",
        instance_features={},
        similar_instances=[],
        prior_configs=priors,
    )
    assert len(state.arms) <= 4


def test_arm_id_is_deterministic(cs: ConfigSpace) -> None:
    proposer = BanditProposer(cs, rng=np.random.default_rng(0))
    cfg = cs.default()
    assert proposer._compute_arm_id(cfg) == proposer._compute_arm_id(dict(cfg))


def test_update_clips_reward(cs: ConfigSpace) -> None:
    proposer = BanditProposer(cs, rng=np.random.default_rng(0))
    state = _empty_state(cs, proposer)
    prop = proposer.propose(state)
    proposer.update(state, prop.arm_id, reward=5.0)
    arm = state.arms[prop.arm_id]
    assert arm.alpha == pytest.approx(2.0)
    assert arm.beta == pytest.approx(1.0)


def test_llm_not_called_when_disabled(cs: ConfigSpace) -> None:
    rng = np.random.default_rng(0)
    proposer = BanditProposer(
        cs, llm_client=None, epsilon_start=1.0, epsilon_decay=1.0, rng=rng
    )
    state = _empty_state(cs, proposer)
    first = proposer.propose(state)
    proposer.update(state, first.arm_id, reward=0.5)
    prop = proposer.propose(state)
    assert prop.source != "llm"
