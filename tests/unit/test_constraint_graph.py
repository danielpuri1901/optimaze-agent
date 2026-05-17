"""Tests for `optimaze.features.constraint_graph`."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import scipy.sparse as sp

from optimaze.features.constraint_graph import (
    ConstraintGraphFeatures,
    extract_features,
    extract_features_from_mps,
)


def _install_fake_gurobipy(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Install a minimal fake `gurobipy` so `extract_features` can be tested without a license."""
    grb = types.SimpleNamespace(
        BINARY="B",
        INTEGER="I",
        CONTINUOUS="C",
        LESS_EQUAL="<",
        GREATER_EQUAL=">",
        EQUAL="=",
    )
    fake = types.ModuleType("gurobipy")
    fake.GRB = grb
    fake.Model = object
    monkeypatch.setitem(sys.modules, "gurobipy", fake)
    return grb


def _make_fake_model(grb: types.SimpleNamespace) -> MagicMock:
    """Toy 3 constraint x 4 var MIP.

    A = [[1, 2, 0, 0],
         [0, 3, 4, 0],
         [5, 0, 0, 6]]

    vtypes:   binary, integer, continuous, binary
    senses:   <=,     >=,      ==
    obj:      [1.0, 0.0, -2.0, 3.0]
    """
    a = sp.csr_matrix(
        np.array(
            [
                [1.0, 2.0, 0.0, 0.0],
                [0.0, 3.0, 4.0, 0.0],
                [5.0, 0.0, 0.0, 6.0],
            ]
        )
    )

    var_types = [grb.BINARY, grb.INTEGER, grb.CONTINUOUS, grb.BINARY]
    obj = [1.0, 0.0, -2.0, 3.0]
    gvars = []
    for vt in var_types:
        v = MagicMock()
        v.VType = vt
        gvars.append(v)

    senses = [grb.LESS_EQUAL, grb.GREATER_EQUAL, grb.EQUAL]
    gconstrs = []
    for s in senses:
        c = MagicMock()
        c.Sense = s
        gconstrs.append(c)

    model = MagicMock()
    model.NumVars = 4
    model.NumConstrs = 3
    model.getA.return_value = a
    model.getVars.return_value = gvars
    model.getConstrs.return_value = gconstrs

    def get_attr(attr: str, items: list) -> list:
        if attr == "Obj":
            return obj
        raise AssertionError(f"unexpected getAttr({attr!r})")

    model.getAttr.side_effect = get_attr
    return model


def test_extract_features_hand_calculated(monkeypatch: pytest.MonkeyPatch) -> None:
    grb = _install_fake_gurobipy(monkeypatch)
    model = _make_fake_model(grb)

    f = extract_features(model)

    assert isinstance(f, ConstraintGraphFeatures)
    assert f.n_vars == 4
    assert f.n_constraints == 3
    assert f.n_binary == 2
    assert f.n_integer == 1
    assert f.n_continuous == 1
    assert f.n_nonzeros == 6
    assert f.density == pytest.approx(6 / 12)
    assert f.integrality_ratio == pytest.approx(3 / 4)

    # avg var degree = total nnz / n_vars
    assert f.avg_var_degree == pytest.approx(6 / 4)
    # avg constraint degree = total nnz / n_constraints
    assert f.avg_constraint_degree == pytest.approx(6 / 3)
    # max var degree: var indices 0,1,2,3 appear in {1,2}, {1,1}=2(rows 0+1), {1}, {1} => col counts = [2,2,1,1] => 2
    assert f.max_var_degree == 2
    # max constraint degree: each row has 2 nonzeros
    assert f.max_constraint_degree == 2

    coefs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert f.coef_abs_mean == pytest.approx(coefs.mean())
    assert f.coef_abs_std == pytest.approx(coefs.std())
    assert f.coef_abs_max == pytest.approx(6.0)
    assert f.coef_abs_min == pytest.approx(1.0)

    # obj: nonzero entries are [1, -2, 3] -> count 3, mean abs = 2, max abs = 3
    assert f.obj_nonzero_count == 3
    assert f.obj_abs_mean == pytest.approx(2.0)
    assert f.obj_abs_max == pytest.approx(3.0)

    assert f.n_le == 1
    assert f.n_ge == 1
    assert f.n_eq == 1

    assert math.isfinite(f.spectral_radius_approx)
    assert math.isfinite(f.second_largest_singular_approx)
    assert f.spectral_radius_approx > 0
    assert f.second_largest_singular_approx >= 0


def test_extract_features_spectral_finite(monkeypatch: pytest.MonkeyPatch) -> None:
    grb = _install_fake_gurobipy(monkeypatch)
    model = _make_fake_model(grb)
    f = extract_features(model)
    assert math.isfinite(f.spectral_radius_approx)
    assert math.isfinite(f.second_largest_singular_approx)


def test_large_nonzero_bailout_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock a large sparse matrix; spectral extraction must subsample and stay fast/finite."""
    grb = _install_fake_gurobipy(monkeypatch)

    n = 5000
    m = 4000
    rng = np.random.default_rng(42)
    nnz = 200_000
    rows = rng.integers(0, m, size=nnz)
    cols = rng.integers(0, n, size=nnz)
    data = rng.standard_normal(nnz)
    a = sp.csr_matrix((data, (rows, cols)), shape=(m, n))
    assert a.nnz > 100_000

    gvars = []
    for i in range(n):
        v = MagicMock()
        v.VType = grb.BINARY if i % 2 == 0 else grb.CONTINUOUS
        gvars.append(v)
    gconstrs = []
    for _ in range(m):
        c = MagicMock()
        c.Sense = grb.LESS_EQUAL
        gconstrs.append(c)

    model = MagicMock()
    model.NumVars = n
    model.NumConstrs = m
    model.getA.return_value = a
    model.getVars.return_value = gvars
    model.getConstrs.return_value = gconstrs
    model.getAttr.return_value = [0.0] * n

    import time

    t0 = time.perf_counter()
    f = extract_features(model)
    elapsed = time.perf_counter() - t0

    assert math.isfinite(f.spectral_radius_approx)
    assert math.isfinite(f.second_largest_singular_approx)
    assert f.n_nonzeros > 100_000  # confirms we hit the bail-out threshold
    assert elapsed < 20.0  # bail-out path should be much faster than full SVD


def test_empty_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_gurobipy(monkeypatch)
    model = MagicMock()
    model.NumVars = 0
    model.NumConstrs = 0
    model.getA.return_value = sp.csr_matrix((0, 0))
    model.getVars.return_value = []
    model.getConstrs.return_value = []
    model.getAttr.return_value = []
    f = extract_features(model)
    assert f.n_vars == 0
    assert f.n_constraints == 0
    assert f.n_nonzeros == 0
    assert f.density == 0.0
    assert f.spectral_radius_approx == 0.0


@pytest.mark.gurobi
def test_extract_features_from_mps_dev_instance() -> None:
    catalog_path = Path(__file__).resolve().parents[2] / "data" / "miplib_catalog.json"
    if not catalog_path.exists():
        pytest.skip("miplib_catalog.json not present")
    try:
        import gurobipy  # noqa: F401
    except Exception:
        pytest.skip("gurobipy not importable")

    with catalog_path.open() as fh:
        catalog = json.load(fh)
    dev = [c for c in catalog if c.get("tier") == "dev"]
    if not dev:
        pytest.skip("no dev-tier instances in catalog")
    dev.sort(key=lambda c: c.get("file_size_bytes", 0))
    for entry in dev:
        mps = Path(entry["mps_path"])
        if mps.exists():
            f = extract_features_from_mps(mps)
            assert f.n_vars > 0
            assert f.n_constraints > 0
            assert math.isfinite(f.spectral_radius_approx)
            return
    pytest.skip("no on-disk dev-tier MPS found")
