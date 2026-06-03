"""Tests for the offline instance-index builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from optimaze.features.constraint_graph import ConstraintGraphFeatures
from optimaze.features.instance_embedder import InstanceEmbedder
from optimaze.harness.index_builder import build_instance_index
from optimaze.retrieval.instance_index import InstanceIndex


def _make_features(n_vars: int) -> ConstraintGraphFeatures:
    nnz = n_vars * 5
    total = max(n_vars * 80, 1)
    return ConstraintGraphFeatures(
        n_vars=n_vars,
        n_constraints=80,
        n_binary=n_vars // 3,
        n_integer=n_vars // 10,
        n_continuous=n_vars - n_vars // 3 - n_vars // 10,
        n_nonzeros=nnz,
        density=nnz / total,
        integrality_ratio=0.4,
        avg_var_degree=nnz / max(n_vars, 1),
        avg_constraint_degree=nnz / 80,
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
        spectral_radius_approx=12.3,
        second_largest_singular_approx=6.1,
    )


@dataclass
class _StubInstance:
    name: str
    mps_path: Path
    tier: str = "dev"


class _StubLoader:
    def __init__(self, instances: list[_StubInstance]) -> None:
        self._instances = instances

    def iter(self, tier: str | None = None):  # noqa: ANN201
        for inst in self._instances:
            if tier is None or inst.tier == tier:
                yield inst

    def all(self) -> list[_StubInstance]:
        return list(self._instances)


def test_build_instance_index_persists_index_and_normalizer(tmp_path: Path) -> None:
    instances = [
        _StubInstance("small", Path("/tmp/small.mps")),
        _StubInstance("medium", Path("/tmp/medium.mps")),
        _StubInstance("large", Path("/tmp/large.mps")),
    ]
    sizes = {"small": 50, "medium": 5_000, "large": 500_000}

    def fake_extract(path: Path) -> ConstraintGraphFeatures:
        return _make_features(sizes[path.stem])

    index_dir = tmp_path / "index"
    norm_path = tmp_path / "normalizer.npz"

    result = build_instance_index(
        _StubLoader(instances), index_dir, norm_path, extract_fn=fake_extract
    )

    assert result.n_instances == 3
    assert result.n_skipped == 0
    assert norm_path.exists()
    assert (index_dir / "index.faiss").exists()
    assert (index_dir / "metadata.json").exists()

    # Reload and verify k-NN works with a fitted (non-identity) normalizer.
    index = InstanceIndex.load(index_dir)
    assert len(index) == 3
    embedder = InstanceEmbedder(normalizer_path=norm_path)
    vec = embedder.embed(_make_features(60))  # structurally close to "small"
    neighbors = index.knn(vec, k=2, exclude_id="small")
    assert neighbors
    # Nearest to a tiny instance should be the mid-size one, not the huge one.
    assert neighbors[0].instance_id == "medium"


def test_build_instance_index_skips_failed_extractions(tmp_path: Path) -> None:
    instances = [
        _StubInstance("ok1", Path("/tmp/ok1.mps")),
        _StubInstance("bad", Path("/tmp/bad.mps")),
        _StubInstance("ok2", Path("/tmp/ok2.mps")),
    ]

    def fake_extract(path: Path) -> ConstraintGraphFeatures:
        if path.stem == "bad":
            raise RuntimeError("unreadable model")
        return _make_features(100)

    result = build_instance_index(
        _StubLoader(instances), tmp_path / "idx", tmp_path / "n.npz", extract_fn=fake_extract
    )
    assert result.n_instances == 2
    assert result.n_skipped == 1
