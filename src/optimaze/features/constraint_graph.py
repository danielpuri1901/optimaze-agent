"""Structural feature extraction from a Gurobi MIP model.

The constraint graph is the bipartite graph (variables, constraints) with edges
weighted by coefficient values. We extract size, integrality, degree, coefficient,
sense, and cheap spectral features as a fixed schema suitable for downstream
embedding and k-NN retrieval.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    import gurobipy

_LARGE_NNZ_THRESHOLD = 100_000
_SPECTRAL_SAMPLE_DIM = 2000
_POWER_ITERATIONS = 50
_RANDOMIZED_SVD_OVERSAMPLES = 5


@dataclass
class ConstraintGraphFeatures:
    """Fixed schema of structural features extracted from a MIP model."""

    n_vars: int
    n_constraints: int
    n_binary: int
    n_integer: int
    n_continuous: int
    n_nonzeros: int
    density: float
    integrality_ratio: float
    avg_var_degree: float
    avg_constraint_degree: float
    max_var_degree: int
    max_constraint_degree: int
    coef_abs_mean: float
    coef_abs_std: float
    coef_abs_max: float
    coef_abs_min: float
    obj_nonzero_count: int
    obj_abs_mean: float
    obj_abs_max: float
    n_le: int
    n_ge: int
    n_eq: int
    spectral_radius_approx: float
    second_largest_singular_approx: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _vtype_counts(gp_module: Any, gvars: list[Any]) -> tuple[int, int, int]:
    n_binary = 0
    n_integer = 0
    n_continuous = 0
    binary_code = gp_module.GRB.BINARY
    integer_code = gp_module.GRB.INTEGER
    for v in gvars:
        vt = v.VType
        if vt == binary_code:
            n_binary += 1
        elif vt == integer_code:
            n_integer += 1
        else:
            n_continuous += 1
    return n_binary, n_integer, n_continuous


def _sense_counts(gp_module: Any, gconstrs: list[Any]) -> tuple[int, int, int]:
    n_le = 0
    n_ge = 0
    n_eq = 0
    s_le = gp_module.GRB.LESS_EQUAL
    s_ge = gp_module.GRB.GREATER_EQUAL
    s_eq = gp_module.GRB.EQUAL
    for c in gconstrs:
        s = c.Sense
        if s == s_le:
            n_le += 1
        elif s == s_ge:
            n_ge += 1
        elif s == s_eq:
            n_eq += 1
    return n_le, n_ge, n_eq


def _spectral_features(matrix: sp.spmatrix, rng: np.random.Generator) -> tuple[float, float]:
    """Cheap proxies for spectral radius and second singular value.

    Uses power iteration on A.T @ A for the leading eigenvalue and a tiny
    randomized SVD for k=2 to estimate the second singular value. For very large
    matrices the caller samples rows/cols first.
    """
    m, n = matrix.shape
    if m == 0 or n == 0 or matrix.nnz == 0:
        return 0.0, 0.0

    a_csr = matrix.tocsr().astype(np.float64, copy=False)
    a_csc = a_csr.tocsc()

    b = rng.standard_normal(n).astype(np.float64)
    nrm = np.linalg.norm(b)
    if nrm == 0:
        b[0] = 1.0
    else:
        b /= nrm
    eigval = 0.0
    for _ in range(_POWER_ITERATIONS):
        bb = a_csc @ b
        bb = a_csr.T @ bb
        nrm = np.linalg.norm(bb)
        if nrm == 0 or not math.isfinite(nrm):
            break
        b = bb / nrm
        eigval = nrm
    spectral_radius = float(math.sqrt(max(eigval, 0.0)))

    k = 2
    p = min(k + _RANDOMIZED_SVD_OVERSAMPLES, n)
    omega = rng.standard_normal((n, p)).astype(np.float64)
    y = a_csr @ omega
    q, _ = np.linalg.qr(y)
    bsmall = q.T @ a_csr
    if sp.issparse(bsmall):
        bsmall = bsmall.toarray()
    s = np.linalg.svd(bsmall, compute_uv=False)
    second = float(s[1]) if s.size >= 2 else 0.0
    if not math.isfinite(spectral_radius):
        spectral_radius = 0.0
    if not math.isfinite(second):
        second = 0.0
    return spectral_radius, second


def _maybe_subsample(matrix: sp.spmatrix, rng: np.random.Generator) -> sp.spmatrix:
    if matrix.nnz <= _LARGE_NNZ_THRESHOLD:
        return matrix
    m, n = matrix.shape
    row_k = min(m, _SPECTRAL_SAMPLE_DIM)
    col_k = min(n, _SPECTRAL_SAMPLE_DIM)
    rows = rng.choice(m, size=row_k, replace=False) if row_k < m else np.arange(m)
    cols = rng.choice(n, size=col_k, replace=False) if col_k < n else np.arange(n)
    sub = matrix.tocsr()[rows, :].tocsc()[:, cols]
    return sub


def extract_features(model: gurobipy.Model) -> ConstraintGraphFeatures:
    """Extract structural features from a Gurobi model.

    Lazy-imports gurobipy so the module is importable in environments without it.
    """
    import gurobipy as gp

    model.update()

    n_vars = int(model.NumVars)
    n_constraints = int(model.NumConstrs)

    gvars = list(model.getVars())
    gconstrs = list(model.getConstrs())

    n_binary, n_integer, n_continuous = _vtype_counts(gp, gvars)
    n_le, n_ge, n_eq = _sense_counts(gp, gconstrs)

    a_matrix = model.getA() if n_vars > 0 and n_constraints > 0 else sp.csr_matrix((0, 0))
    if not sp.issparse(a_matrix):
        a_matrix = sp.csr_matrix(a_matrix)
    a_csr = a_matrix.tocsr()
    n_nonzeros = int(a_csr.nnz)

    denom = max(n_vars * n_constraints, 1)
    density = n_nonzeros / denom if denom > 0 else 0.0
    integrality_ratio = (n_binary + n_integer) / n_vars if n_vars > 0 else 0.0

    if n_nonzeros > 0:
        per_constraint = np.asarray((a_csr != 0).sum(axis=1)).reshape(-1)
        per_var = np.asarray((a_csr != 0).sum(axis=0)).reshape(-1)
        avg_var_degree = float(per_var.mean()) if per_var.size else 0.0
        avg_constraint_degree = float(per_constraint.mean()) if per_constraint.size else 0.0
        max_var_degree = int(per_var.max()) if per_var.size else 0
        max_constraint_degree = int(per_constraint.max()) if per_constraint.size else 0

        data = np.abs(a_csr.data)
        coef_abs_mean = float(data.mean())
        coef_abs_std = float(data.std())
        coef_abs_max = float(data.max())
        coef_abs_min = float(data.min())
    else:
        avg_var_degree = 0.0
        avg_constraint_degree = 0.0
        max_var_degree = 0
        max_constraint_degree = 0
        coef_abs_mean = 0.0
        coef_abs_std = 0.0
        coef_abs_max = 0.0
        coef_abs_min = 0.0

    obj_coeffs = np.asarray(model.getAttr("Obj", gvars), dtype=np.float64) if n_vars > 0 else np.zeros(0)
    obj_abs = np.abs(obj_coeffs)
    obj_nonzero_mask = obj_abs > 0
    obj_nonzero_count = int(obj_nonzero_mask.sum())
    if obj_nonzero_count > 0:
        obj_abs_mean = float(obj_abs[obj_nonzero_mask].mean())
        obj_abs_max = float(obj_abs.max())
    else:
        obj_abs_mean = 0.0
        obj_abs_max = 0.0

    rng = np.random.default_rng(0)
    spectral_input = _maybe_subsample(a_csr, rng) if n_nonzeros > 0 else a_csr
    if n_nonzeros > 0:
        spectral_radius_approx, second_largest_singular_approx = _spectral_features(
            spectral_input, rng
        )
    else:
        spectral_radius_approx = 0.0
        second_largest_singular_approx = 0.0

    return ConstraintGraphFeatures(
        n_vars=n_vars,
        n_constraints=n_constraints,
        n_binary=n_binary,
        n_integer=n_integer,
        n_continuous=n_continuous,
        n_nonzeros=n_nonzeros,
        density=float(density),
        integrality_ratio=float(integrality_ratio),
        avg_var_degree=avg_var_degree,
        avg_constraint_degree=avg_constraint_degree,
        max_var_degree=max_var_degree,
        max_constraint_degree=max_constraint_degree,
        coef_abs_mean=coef_abs_mean,
        coef_abs_std=coef_abs_std,
        coef_abs_max=coef_abs_max,
        coef_abs_min=coef_abs_min,
        obj_nonzero_count=obj_nonzero_count,
        obj_abs_mean=obj_abs_mean,
        obj_abs_max=obj_abs_max,
        n_le=n_le,
        n_ge=n_ge,
        n_eq=n_eq,
        spectral_radius_approx=spectral_radius_approx,
        second_largest_singular_approx=second_largest_singular_approx,
    )


def extract_features_from_mps(mps_path: Path) -> ConstraintGraphFeatures:
    """Read `.mps`/`.mps.gz` from disk, extract features, dispose the env."""
    import gurobipy as gp

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    try:
        model = gp.read(str(mps_path), env=env)
        try:
            return extract_features(model)
        finally:
            model.dispose()
    finally:
        env.dispose()
