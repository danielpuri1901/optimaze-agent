"""Turn `ConstraintGraphFeatures` into a fixed-size normalized vector for k-NN.

The embedding layout (24 dimensions) is fixed and documented below. Size-like
features use log1p scaling so MIPLIB's huge dynamic range doesn't dominate
distance metrics. A z-score normalizer can be fit on a training corpus and
saved; the identity transform is used until one is fit or loaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from optimaze.features.constraint_graph import (
    ConstraintGraphFeatures,
    extract_features,
    extract_features_from_mps,
)

if TYPE_CHECKING:
    import gurobipy


_DIM = 24


def _safe_log1p(x: float) -> float:
    return float(np.log1p(max(x, 0.0)))


def _safe_ratio(num: float, denom: float) -> float:
    return float(num / denom) if denom > 0 else 0.0


def _raw_vector(f: ConstraintGraphFeatures) -> np.ndarray:
    total_senses = max(f.n_le + f.n_ge + f.n_eq, 1)
    vec = np.array(
        [
            _safe_log1p(f.n_vars),
            _safe_log1p(f.n_constraints),
            _safe_log1p(f.n_nonzeros),
            _safe_log1p(f.n_binary + f.n_integer),
            _safe_log1p(f.n_continuous),
            float(f.density),
            float(f.integrality_ratio),
            _safe_ratio(f.n_binary, f.n_vars),
            _safe_ratio(f.n_integer, f.n_vars),
            _safe_ratio(f.n_continuous, f.n_vars),
            _safe_log1p(f.avg_var_degree),
            _safe_log1p(f.avg_constraint_degree),
            _safe_log1p(f.max_var_degree),
            _safe_log1p(f.max_constraint_degree),
            _safe_log1p(f.coef_abs_mean),
            _safe_log1p(f.coef_abs_std),
            _safe_log1p(f.coef_abs_max),
            _safe_log1p(f.coef_abs_min),
            _safe_log1p(f.obj_abs_mean),
            _safe_log1p(f.obj_abs_max),
            f.n_le / total_senses,
            f.n_ge / total_senses,
            f.n_eq / total_senses,
            _safe_log1p(f.spectral_radius_approx),
        ],
        dtype=np.float64,
    )
    return vec


class InstanceEmbedder:
    """Convert `ConstraintGraphFeatures` to a normalized fixed-size vector.

    Layout (24 dims):
        0..4   size (log-scaled): n_vars, n_constraints, nnz, n_int_like, n_continuous
        5..9   ratios: density, integrality_ratio, p_binary, p_integer, p_continuous
        10..13 degree stats (log-scaled): avg_var, avg_constr, max_var, max_constr
        14..17 coef magnitude (log-scaled): mean, std, max, min
        18..19 obj coef (log-scaled): mean, max
        20..22 sense ratios: p_le, p_ge, p_eq
        23     spectral_radius_approx (log-scaled)

    Note: `second_largest_singular_approx` is captured by the features
    dataclass but not included in the 24-d embedding to keep the spectral
    contribution to one stable dimension; downstream consumers can still
    inspect it via the raw `ConstraintGraphFeatures`.
    """

    DIM: int = _DIM

    def __init__(self, normalizer_path: Path | None = None) -> None:
        self._mean: np.ndarray = np.zeros(self.DIM, dtype=np.float64)
        self._std: np.ndarray = np.ones(self.DIM, dtype=np.float64)
        self._fitted: bool = False
        if normalizer_path is not None and Path(normalizer_path).exists():
            self._load(Path(normalizer_path))

    def embed(self, features: ConstraintGraphFeatures) -> np.ndarray:
        vec = _raw_vector(features)
        normed = (vec - self._mean) / self._std
        return normed.astype(np.float32, copy=False)

    def embed_model(self, model: gurobipy.Model) -> np.ndarray:
        return self.embed(extract_features(model))

    def embed_mps(self, mps_path: Path) -> np.ndarray:
        return self.embed(extract_features_from_mps(mps_path))

    def fit_normalizer(self, all_features: list[ConstraintGraphFeatures]) -> None:
        if not all_features:
            raise ValueError("fit_normalizer requires at least one features sample")
        matrix = np.stack([_raw_vector(f) for f in all_features], axis=0)
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        self._mean = mean
        self._std = std
        self._fitted = True

    def save_normalizer(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self._mean, std=self._std, fitted=np.array(self._fitted))

    def _load(self, path: Path) -> None:
        npz_path = path
        if not npz_path.exists() and path.with_suffix(path.suffix + ".npz").exists():
            npz_path = path.with_suffix(path.suffix + ".npz")
        with np.load(npz_path, allow_pickle=False) as data:
            mean = np.asarray(data["mean"], dtype=np.float64)
            std = np.asarray(data["std"], dtype=np.float64)
            if mean.shape != (self.DIM,) or std.shape != (self.DIM,):
                raise ValueError(
                    f"normalizer shape mismatch: expected ({self.DIM},), got {mean.shape}/{std.shape}"
                )
            self._mean = mean
            self._std = np.where(std < 1e-12, 1.0, std)
            self._fitted = bool(data["fitted"]) if "fitted" in data.files else True
