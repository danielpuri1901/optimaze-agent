"""Tests for `optimaze.core.config_space`."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from optimaze.core.config_space import PARAM_DEFS, ConfigSpace, ParamDef

EXPECTED_PARAMS: dict[str, tuple[str, float, float, float]] = {
    "Method": ("int", 0, 5, -1),
    "MIPFocus": ("int", 0, 3, 0),
    "Cuts": ("int", -1, 3, -1),
    "Heuristics": ("float", 0.0, 1.0, 0.05),
    "Presolve": ("int", -1, 2, -1),
    "Symmetry": ("int", -1, 2, -1),
    "VarBranch": ("int", -1, 3, -1),
    "BranchDir": ("int", -1, 1, 0),
    "NodeMethod": ("int", 0, 2, 1),
}


def test_param_defs_has_exactly_nine() -> None:
    assert len(PARAM_DEFS) == 9


def test_param_defs_match_spec() -> None:
    by_name = {p.name: p for p in PARAM_DEFS}
    assert set(by_name.keys()) == set(EXPECTED_PARAMS.keys())
    for name, (kind, lo, hi, default) in EXPECTED_PARAMS.items():
        p = by_name[name]
        assert p.kind == kind, f"{name} kind"
        assert p.low == lo, f"{name} low"
        assert p.high == hi, f"{name} high"
        assert p.default == default, f"{name} default"
        assert p.description, f"{name} description must be non-empty"


def test_param_def_is_frozen() -> None:
    p = PARAM_DEFS[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.name = "Other"  # type: ignore[misc]


def test_iteration() -> None:
    space = ConfigSpace()
    names = [p.name for p in space]
    assert names == [p.name for p in PARAM_DEFS]
    assert len(space) == 9


def test_default_config() -> None:
    space = ConfigSpace()
    cfg = space.default()
    assert set(cfg.keys()) == set(EXPECTED_PARAMS.keys())
    for name, (_, _, _, default) in EXPECTED_PARAMS.items():
        if isinstance(default, float) and not float(default).is_integer():
            assert cfg[name] == pytest.approx(default)
        else:
            assert cfg[name] == int(default) if EXPECTED_PARAMS[name][0] == "int" else default
    assert space.is_valid(cfg)


def test_sample_returns_valid_configs_many() -> None:
    space = ConfigSpace()
    rng = np.random.default_rng(0)
    for _ in range(1000):
        cfg = space.sample(rng)
        assert space.is_valid(cfg)
        for p in PARAM_DEFS:
            v = cfg[p.name]
            if p.kind == "int":
                assert isinstance(v, int)
                assert p.low <= v <= p.high
            else:
                assert isinstance(v, float)
                assert p.low <= v <= p.high


def test_sample_covers_int_range() -> None:
    space = ConfigSpace()
    rng = np.random.default_rng(1)
    seen: dict[str, set[int]] = {p.name: set() for p in PARAM_DEFS if p.kind == "int"}
    for _ in range(500):
        cfg = space.sample(rng)
        for name in seen:
            seen[name].add(int(cfg[name]))
    for name, values in seen.items():
        p = next(p for p in PARAM_DEFS if p.name == name)
        expected = set(range(int(p.low), int(p.high) + 1))
        assert values == expected, f"{name} did not cover full range, saw {values}"


def test_nearby_actually_perturbs() -> None:
    space = ConfigSpace()
    rng = np.random.default_rng(2)
    base = space.default()
    for _ in range(50):
        out = space.nearby(base, rng)
        assert out != base
        assert space.is_valid(out)


def test_nearby_changes_at_most_two_params() -> None:
    space = ConfigSpace()
    rng = np.random.default_rng(3)
    base = space.sample(rng)
    for _ in range(100):
        out = space.nearby(base, rng)
        diffs = [k for k in base if out[k] != base[k]]
        assert 1 <= len(diffs) <= 2


def test_serialize_roundtrip() -> None:
    space = ConfigSpace()
    rng = np.random.default_rng(4)
    for _ in range(50):
        cfg = space.sample(rng)
        s = space.serialize(cfg)
        again = space.deserialize(s)
        assert again == cfg


def test_serialize_is_deterministic() -> None:
    space = ConfigSpace()
    cfg: dict[str, Any] = {p.name: p.default for p in PARAM_DEFS}
    shuffled: dict[str, Any] = dict(reversed(list(cfg.items())))
    assert space.serialize(cfg) == space.serialize(shuffled)


def test_serialize_sorted_keys() -> None:
    space = ConfigSpace()
    s = space.serialize(space.default())
    keys_in_order = [
        part.split(":")[0].strip('"') for part in s.strip("{}").split(",")
    ]
    assert keys_in_order == sorted(keys_in_order)


def test_is_valid_rejects_out_of_range() -> None:
    space = ConfigSpace()
    cfg = space.default()
    cfg["MIPFocus"] = 99
    assert not space.is_valid(cfg)


def test_is_valid_rejects_missing_keys() -> None:
    space = ConfigSpace()
    cfg = space.default()
    del cfg["Method"]
    assert not space.is_valid(cfg)


def test_is_valid_rejects_wrong_type() -> None:
    space = ConfigSpace()
    cfg = space.default()
    cfg["MIPFocus"] = 1.5  # int param given a non-integer
    assert not space.is_valid(cfg)


class _MockGurobiModel:
    """Stand-in for gurobipy.Model.setParam — records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float | int]] = []

    def setParam(self, name: str, value: float | int) -> None:  # noqa: N802 - gurobipy API
        self.calls.append((name, value))


def test_apply_to_model_calls_set_param_for_each_def() -> None:
    space = ConfigSpace()
    cfg = space.default()
    model = _MockGurobiModel()
    space.apply_to_model(model, cfg)

    assert len(model.calls) == len(PARAM_DEFS)
    assert {name for name, _ in model.calls} == {p.name for p in PARAM_DEFS}

    by_param = dict(model.calls)
    for p in PARAM_DEFS:
        v = by_param[p.name]
        if p.kind == "int":
            assert isinstance(v, int)
        else:
            assert isinstance(v, float)


def test_apply_to_model_casts_floats_to_int_for_int_params() -> None:
    space = ConfigSpace()
    cfg = space.default()
    cfg["MIPFocus"] = 2.0  # type: ignore[assignment]
    model = _MockGurobiModel()
    space.apply_to_model(model, cfg)
    by_param = dict(model.calls)
    assert by_param["MIPFocus"] == 2
    assert isinstance(by_param["MIPFocus"], int)


def test_paramdef_dataclass_fields() -> None:
    p = ParamDef("Foo", "int", 0, 1, 0, "desc")
    assert p.name == "Foo"
    assert p.kind == "int"
