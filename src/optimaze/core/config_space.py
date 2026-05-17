"""Gurobi tunable parameter space."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class ParamDef:
    """Definition of one tunable Gurobi parameter."""

    name: str
    kind: Literal["int", "float"]
    low: float
    high: float
    default: float
    description: str


PARAM_DEFS: list[ParamDef] = [
    ParamDef("Method", "int", 0, 5, -1, "Root LP method"),
    ParamDef("MIPFocus", "int", 0, 3, 0, "Feasibility vs. bound vs. balanced"),
    ParamDef("Cuts", "int", -1, 3, -1, "Cut aggressiveness"),
    ParamDef("Heuristics", "float", 0.0, 1.0, 0.05, "Heuristic effort"),
    ParamDef("Presolve", "int", -1, 2, -1, "Presolve aggressiveness"),
    ParamDef("Symmetry", "int", -1, 2, -1, "Symmetry detection"),
    ParamDef("VarBranch", "int", -1, 3, -1, "Branching strategy"),
    ParamDef("BranchDir", "int", -1, 1, 0, "Branch direction"),
    ParamDef("NodeMethod", "int", 0, 2, 1, "Node LP method"),
]


# Gurobi defaults for Method and Presolve are -1 ("automatic"), which sits outside
# the documented [0,5] / [-1,2] tunable ranges in the spec. We accept the -1 sentinel
# as a valid default but `sample()` only draws from the tunable range above.
_DEFAULT_SENTINELS: dict[str, set[float]] = {
    "Method": {-1.0},
}


Config = dict[str, float | int]


class ConfigSpace:
    """The 9-parameter Gurobi tunable space."""

    def __init__(self, params: list[ParamDef] | None = None) -> None:
        self._params: list[ParamDef] = list(params) if params is not None else list(PARAM_DEFS)
        self._by_name: dict[str, ParamDef] = {p.name: p for p in self._params}

    def __iter__(self) -> Iterator[ParamDef]:
        return iter(self._params)

    def __len__(self) -> int:
        return len(self._params)

    @property
    def names(self) -> list[str]:
        """Parameter names in canonical order."""
        return [p.name for p in self._params]

    def default(self) -> Config:
        """Return a config containing each param's Gurobi default."""
        return {p.name: self._cast(p, p.default) for p in self._params}

    def sample(self, rng: np.random.Generator) -> Config:
        """Draw a uniformly-random valid config."""
        cfg: Config = {}
        for p in self._params:
            if p.kind == "int":
                cfg[p.name] = int(rng.integers(int(p.low), int(p.high) + 1))
            else:
                cfg[p.name] = float(rng.uniform(p.low, p.high))
        return cfg

    def nearby(self, config: Config, rng: np.random.Generator, scale: int = 1) -> Config:
        """Perturb one or two params of `config` and return the new config."""
        if not self._params:
            return dict(config)

        out: Config = dict(config)
        n_perturb = int(rng.integers(1, 3))
        n_perturb = min(n_perturb, len(self._params))
        indices = rng.choice(len(self._params), size=n_perturb, replace=False)

        for idx in indices:
            p = self._params[int(idx)]
            current = float(out.get(p.name, p.default))
            out[p.name] = self._perturb(p, current, rng, scale)

        # Guarantee at least one param actually changed; otherwise force a step on
        # the first selected param. This keeps callers from getting stuck on
        # degenerate single-value dims (e.g. a 2-value int that re-sampled to itself).
        if all(out[p.name] == config.get(p.name) for p in self._params):
            forced_idx = int(indices[0])
            p = self._params[forced_idx]
            out[p.name] = self._force_step(p, float(out[p.name]))

        return out

    def _perturb(
        self, p: ParamDef, current: float, rng: np.random.Generator, scale: int
    ) -> float | int:
        if p.kind == "int":
            span = max(1, int(round((p.high - p.low) * 0.25 * scale)))
            step = int(rng.integers(-span, span + 1))
            new = int(round(current)) + step
            new = int(np.clip(new, p.low, p.high))
            return new
        sigma = (p.high - p.low) * 0.1 * scale
        new = float(np.clip(current + rng.normal(0.0, sigma), p.low, p.high))
        return new

    def _force_step(self, p: ParamDef, current: float) -> float | int:
        if p.kind == "int":
            hi = int(p.high)
            cur = int(round(current))
            if cur < hi:
                return cur + 1
            return cur - 1
        mid = (p.low + p.high) / 2
        return float(p.low if current >= mid else p.high)

    def serialize(self, config: Config) -> str:
        """Deterministic JSON serialization (sorted keys, no whitespace)."""
        canonical = {p.name: self._cast(p, config[p.name]) for p in self._params if p.name in config}
        return json.dumps(canonical, sort_keys=True, separators=(",", ":"))

    def deserialize(self, s: str) -> Config:
        """Inverse of `serialize`."""
        raw: dict[str, Any] = json.loads(s)
        out: Config = {}
        for name, value in raw.items():
            p = self._by_name.get(name)
            if p is None:
                continue
            out[name] = self._cast(p, value)
        return out

    def is_valid(self, config: Config) -> bool:
        """True iff every defined param is present and within its range."""
        for p in self._params:
            if p.name not in config:
                return False
            value = config[p.name]
            if p.kind == "int" and not isinstance(value, int):
                return False
            if p.kind == "float" and not isinstance(value, int | float):
                return False
            fvalue = float(value)
            sentinels = _DEFAULT_SENTINELS.get(p.name, set())
            if fvalue in sentinels:
                continue
            if fvalue < p.low or fvalue > p.high:
                return False
        return True

    def apply_to_model(self, model: Any, config: Config) -> None:
        """Set each tunable parameter on a `gurobipy.Model`-like object."""
        for p in self._params:
            if p.name not in config:
                continue
            model.setParam(p.name, self._cast(p, config[p.name]))

    @staticmethod
    def _cast(p: ParamDef, value: float | int) -> float | int:
        if p.kind == "int":
            return int(round(float(value)))
        return float(value)
