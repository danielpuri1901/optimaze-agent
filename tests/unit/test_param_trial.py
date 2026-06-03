"""Unit tests for the parameter-only trial runner."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from optimaze.trials.param_trial import TrialSpec, run_param_trial


def _spec(tmp_path: Path, *, exists: bool = True, **overrides: Any) -> TrialSpec:
    model_path = tmp_path / "toy.mps"
    if exists:
        model_path.write_text("dummy")
    kwargs: dict[str, Any] = {
        "instance_id": "toy",
        "model_path": model_path,
        "config": {"Method": 2, "MIPFocus": 1, "Heuristics": 0.25},
        "timeout_s": 10.0,
    }
    kwargs.update(overrides)
    return TrialSpec(**kwargs)


class _FakeGurobiError(Exception):
    pass


class _FakeModel:
    def __init__(self, *, status: int, runtime: float = 0.5, obj: float | None = 42.0,
                 gap: float = 0.0, nodes: int = 7, raise_on_optimize: bool = False) -> None:
        self._status = status
        self._runtime = runtime
        self._obj = obj
        self._gap = gap
        self._nodes = nodes
        self._raise = raise_on_optimize
        self.params: dict[str, Any] = {}

    def setParam(self, name: str, value: Any) -> None:  # noqa: N802 - Gurobi API
        self.params[name] = value

    def optimize(self) -> None:
        if self._raise:
            raise _FakeGurobiError("boom")

    @property
    def Status(self) -> int:  # noqa: N802
        return self._status

    @property
    def Runtime(self) -> float:  # noqa: N802
        return self._runtime

    @property
    def ObjVal(self) -> float:  # noqa: N802
        if self._obj is None:
            raise _FakeGurobiError("no incumbent")
        return self._obj

    @property
    def MIPGap(self) -> float:  # noqa: N802
        return self._gap

    @property
    def NodeCount(self) -> int:  # noqa: N802
        return self._nodes

    def dispose(self) -> None:
        pass


class _FakeEnv:
    def setParam(self, name: str, value: Any) -> None:  # noqa: N802
        pass

    def start(self) -> None:
        pass

    def dispose(self) -> None:
        pass


def _install_fake_gurobipy(monkeypatch: pytest.MonkeyPatch, model: _FakeModel) -> None:
    fake = types.ModuleType("gurobipy")

    def _env(empty: bool = False) -> _FakeEnv:  # noqa: ARG001
        return _FakeEnv()

    fake.Env = _env  # type: ignore[attr-defined]
    fake.GurobiError = _FakeGurobiError  # type: ignore[attr-defined]

    def _read(_path: str, env: Any = None) -> _FakeModel:  # noqa: ARG001
        return model

    fake.read = _read  # type: ignore[attr-defined]

    grb = types.SimpleNamespace(TIME_LIMIT=9, OPTIMAL=2, INFEASIBLE=3)
    fake.GRB = grb  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "gurobipy", fake)


def test_missing_model_file_sets_error(tmp_path: Path) -> None:
    spec = _spec(tmp_path, exists=False)
    outcome = run_param_trial(spec)
    assert outcome.status == -1
    assert outcome.error is not None
    assert "not found" in outcome.error
    assert outcome.objective is None


def test_success_path_via_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _FakeModel(status=2, runtime=1.25, obj=99.5, gap=0.01, nodes=42)
    _install_fake_gurobipy(monkeypatch, model)

    spec = _spec(tmp_path, timeout_s=30.0, seed=7)
    outcome = run_param_trial(spec)

    assert outcome.error is None
    assert outcome.status == 2
    assert outcome.objective == pytest.approx(99.5)
    assert outcome.gap == pytest.approx(0.01)
    assert outcome.bb_nodes == 42
    assert outcome.solve_time_s >= 0.0
    assert outcome.hit_time_limit is False
    assert model.params.get("TimeLimit") == pytest.approx(30.0)
    assert model.params.get("Seed") == 7
    assert model.params.get("LogToConsole") == 0
    assert model.params.get("Method") == 2


def test_solve_time_uses_measured_wall_not_gurobi_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Gurobi self-reports an absurd Runtime, but optimize() returns ~instantly.
    # Under heavy system load model.Runtime detaches from reality (observed:
    # 110s reported vs 8.9s actually elapsed), so the harness must measure solve
    # time with its OWN wall clock instead of trusting Gurobi's self-report.
    model = _FakeModel(status=2, runtime=999.0)
    _install_fake_gurobipy(monkeypatch, model)

    spec = _spec(tmp_path)
    outcome = run_param_trial(spec)

    assert outcome.solve_time_s < 5.0
    assert outcome.solve_time_s != pytest.approx(999.0)


def test_hit_time_limit_maps_correctly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _FakeModel(status=9, runtime=10.0, obj=None, gap=float("inf"), nodes=12345)
    _install_fake_gurobipy(monkeypatch, model)

    spec = _spec(tmp_path, timeout_s=10.0)
    outcome = run_param_trial(spec)

    assert outcome.status == 9
    assert outcome.hit_time_limit is True
    assert outcome.objective is None
    assert outcome.bb_nodes == 12345


def test_log_path_param_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _FakeModel(status=2)
    _install_fake_gurobipy(monkeypatch, model)

    log = tmp_path / "logs" / "trial.log"
    spec = _spec(tmp_path, log_path=log)
    outcome = run_param_trial(spec)
    assert outcome.log_path == str(log)
    assert model.params.get("LogFile") == str(log)
    assert log.parent.exists()


def test_gurobi_error_during_optimize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _FakeModel(status=2, raise_on_optimize=True)
    _install_fake_gurobipy(monkeypatch, model)

    spec = _spec(tmp_path)
    outcome = run_param_trial(spec)
    assert outcome.status == -1
    assert outcome.error is not None
    assert "boom" in outcome.error
