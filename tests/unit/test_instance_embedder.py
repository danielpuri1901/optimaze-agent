"""Tests for `optimaze.features.instance_embedder`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from optimaze.features.constraint_graph import ConstraintGraphFeatures
from optimaze.features.instance_embedder import InstanceEmbedder


def _make_features(
    *,
    n_vars: int = 100,
    n_constraints: int = 80,
    n_binary: int = 30,
    n_integer: int = 10,
    n_continuous: int = 60,
    n_nonzeros: int = 500,
    spectral: float = 12.3,
) -> ConstraintGraphFeatures:
    total = max(n_vars * n_constraints, 1)
    return ConstraintGraphFeatures(
        n_vars=n_vars,
        n_constraints=n_constraints,
        n_binary=n_binary,
        n_integer=n_integer,
        n_continuous=n_continuous,
        n_nonzeros=n_nonzeros,
        density=n_nonzeros / total,
        integrality_ratio=(n_binary + n_integer) / max(n_vars, 1),
        avg_var_degree=n_nonzeros / max(n_vars, 1),
        avg_constraint_degree=n_nonzeros / max(n_constraints, 1),
        max_var_degree=12,
        max_constraint_degree=15,
        coef_abs_mean=1.5,
        coef_abs_std=0.8,
        coef_abs_max=10.0,
        coef_abs_min=0.01,
        obj_nonzero_count=20,
        obj_abs_mean=2.0,
        obj_abs_max=5.0,
        n_le=40,
        n_ge=20,
        n_eq=20,
        spectral_radius_approx=spectral,
        second_largest_singular_approx=spectral / 2,
    )


def test_dim_matches_embed_shape() -> None:
    emb = InstanceEmbedder()
    v = emb.embed(_make_features())
    assert v.shape == (InstanceEmbedder.DIM,)
    assert v.dtype == np.float32


def test_identity_normalizer_idempotent() -> None:
    emb = InstanceEmbedder()
    f = _make_features()
    v1 = emb.embed(f)
    v2 = emb.embed(f)
    np.testing.assert_array_equal(v1, v2)


def test_identity_no_normalization_applied() -> None:
    """Without fitting, embed should equal the raw vector (within float32 cast)."""
    from optimaze.features.instance_embedder import _raw_vector

    emb = InstanceEmbedder()
    f = _make_features()
    v = emb.embed(f)
    raw = _raw_vector(f).astype(np.float32)
    np.testing.assert_allclose(v, raw, rtol=1e-6, atol=1e-6)


def test_fit_normalizer_unit_variance_zero_mean() -> None:
    rng = np.random.default_rng(0)
    samples: list[ConstraintGraphFeatures] = []
    for _ in range(50):
        nv = int(rng.integers(10, 10_000))
        nc = int(rng.integers(10, 10_000))
        nnz = int(rng.integers(nc, nv * nc // 2 + nc))
        nb = int(rng.integers(0, nv))
        ni = int(rng.integers(0, max(nv - nb, 1)))
        samples.append(
            _make_features(
                n_vars=nv,
                n_constraints=nc,
                n_binary=nb,
                n_integer=ni,
                n_continuous=max(nv - nb - ni, 0),
                n_nonzeros=nnz,
                spectral=float(rng.uniform(0.1, 100.0)),
            )
        )

    emb = InstanceEmbedder()
    emb.fit_normalizer(samples)
    matrix = np.stack([emb.embed(f) for f in samples], axis=0).astype(np.float64)

    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    np.testing.assert_allclose(means, np.zeros_like(means), atol=1e-5)
    # Some dims may be constant across samples (kept as std=1 by fit); allow those.
    for d in range(InstanceEmbedder.DIM):
        assert stds[d] == pytest.approx(1.0, abs=1e-5) or stds[d] == pytest.approx(0.0, abs=1e-5)


def test_save_load_round_trip(tmp_path: Path) -> None:
    emb = InstanceEmbedder()
    samples = [_make_features(n_vars=int(n)) for n in (50, 500, 5_000, 50_000)]
    emb.fit_normalizer(samples)
    f = _make_features(n_vars=1234)
    expected = emb.embed(f)

    out = tmp_path / "norm.npz"
    emb.save_normalizer(out)

    emb2 = InstanceEmbedder(normalizer_path=out)
    got = emb2.embed(f)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


def test_log_scaling_compresses_dynamic_range() -> None:
    """Log scaling on size-like dims means a tiny vs huge instance differ by a manageable scalar."""
    emb = InstanceEmbedder()
    small = _make_features(
        n_vars=5, n_constraints=4, n_binary=1, n_integer=1, n_continuous=3, n_nonzeros=8
    )
    huge = _make_features(
        n_vars=2_000_000,
        n_constraints=1_500_000,
        n_binary=600_000,
        n_integer=200_000,
        n_continuous=1_200_000,
        n_nonzeros=20_000_000,
    )
    vs = emb.embed(small)
    vh = emb.embed(huge)
    diff = float(np.linalg.norm(vh - vs))
    # Without log scaling, raw diff would be on the order of 1e7. Log-scaled it
    # should be well under 100 for a 24-d vector.
    assert diff < 100.0
