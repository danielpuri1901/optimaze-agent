"""Unit tests for `optimaze.retrieval.instance_index.InstanceIndex`."""

from __future__ import annotations

import numpy as np
import pytest

from optimaze.features.instance_embedder import InstanceEmbedder
from optimaze.retrieval.instance_index import IndexEntry, InstanceIndex, KNNResult

DIM = InstanceEmbedder.DIM


def _entry(name: str, tier: str = "dev", **meta: object) -> IndexEntry:
    return IndexEntry(instance_id=name, tier=tier, metadata=dict(meta))


def test_empty_index_len_zero_and_knn_empty() -> None:
    idx = InstanceIndex()
    assert len(idx) == 0
    q = np.zeros(DIM, dtype=np.float32)
    assert idx.knn(q, k=5) == []


def test_dim_default_matches_embedder() -> None:
    idx = InstanceIndex()
    assert idx.DIM == InstanceEmbedder.DIM
    assert idx.dim == InstanceEmbedder.DIM


def test_add_single_self_match_distance_zero() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    v = rng.standard_normal(DIM).astype(np.float32)
    idx.add(v, _entry("alpha"))
    results = idx.knn(v, k=1)
    assert len(results) == 1
    assert results[0].instance_id == "alpha"
    assert results[0].distance == pytest.approx(0.0, abs=1e-5)
    assert isinstance(results[0], KNNResult)


def test_knn_returns_k_nearest_sorted_ascending() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    vecs = rng.standard_normal((10, DIM)).astype(np.float32)
    for i, v in enumerate(vecs):
        idx.add(v, _entry(f"inst_{i}"))

    query = rng.standard_normal(DIM).astype(np.float32)
    results = idx.knn(query, k=3)
    assert len(results) == 3
    distances = [r.distance for r in results]
    assert distances == sorted(distances)

    # Verify they are actually the 3 closest by brute force.
    expected_order = np.argsort(np.linalg.norm(vecs - query, axis=1) ** 2)[:3]
    assert [r.instance_id for r in results] == [f"inst_{i}" for i in expected_order]


def test_add_batch_matches_loop_add() -> None:
    rng = np.random.default_rng(seed=42)
    vecs = rng.standard_normal((8, DIM)).astype(np.float32)
    entries = [_entry(f"x_{i}") for i in range(8)]

    looped = InstanceIndex()
    for v, e in zip(vecs, entries, strict=True):
        looped.add(v, e)

    batched = InstanceIndex()
    batched.add_batch(vecs, entries)

    assert len(looped) == len(batched) == 8

    query = rng.standard_normal(DIM).astype(np.float32)
    r_loop = looped.knn(query, k=5)
    r_batch = batched.knn(query, k=5)
    assert [r.instance_id for r in r_loop] == [r.instance_id for r in r_batch]
    for a, b in zip(r_loop, r_batch, strict=True):
        assert a.distance == pytest.approx(b.distance, abs=1e-6)


def test_exclude_id_skips_matching_entry() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    vecs = rng.standard_normal((6, DIM)).astype(np.float32)
    for i, v in enumerate(vecs):
        idx.add(v, _entry(f"inst_{i}"))

    # Query identical to inst_2; without exclude, top result is inst_2 distance 0.
    query = vecs[2]
    no_excl = idx.knn(query, k=3)
    assert no_excl[0].instance_id == "inst_2"

    excl = idx.knn(query, k=3, exclude_id="inst_2")
    assert len(excl) == 3
    assert all(r.instance_id != "inst_2" for r in excl)

    # Same via the explicit method.
    excl2 = idx.knn_with_exclude(query, k=3, exclude_id="inst_2")
    assert [r.instance_id for r in excl] == [r.instance_id for r in excl2]


def test_save_and_load_roundtrip_preserves_results(tmp_path) -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    vecs = rng.standard_normal((12, DIM)).astype(np.float32)
    entries = [
        _entry(f"inst_{i}", tier="ci" if i % 2 == 0 else "dev", difficulty=float(i))
        for i in range(12)
    ]
    idx.add_batch(vecs, entries)

    save_dir = tmp_path / "index_dir"
    idx.save(save_dir)
    assert (save_dir / "index.faiss").exists()
    assert (save_dir / "metadata.json").exists()

    loaded = InstanceIndex.load(save_dir)
    assert len(loaded) == len(idx) == 12

    query = rng.standard_normal(DIM).astype(np.float32)
    r_orig = idx.knn(query, k=5)
    r_loaded = loaded.knn(query, k=5)
    assert [r.instance_id for r in r_orig] == [r.instance_id for r in r_loaded]
    for a, b in zip(r_orig, r_loaded, strict=True):
        assert a.distance == pytest.approx(b.distance, abs=1e-6)
        assert a.entry.tier == b.entry.tier
        assert a.entry.metadata == b.entry.metadata


def test_load_missing_directory_raises_file_not_found(tmp_path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        InstanceIndex.load(missing)


def test_save_creates_missing_parent_directory(tmp_path) -> None:
    idx = InstanceIndex()
    v = np.zeros(DIM, dtype=np.float32)
    idx.add(v, _entry("only"))
    target = tmp_path / "nested" / "deep" / "idx"
    idx.save(target)
    assert (target / "index.faiss").exists()


def test_float64_input_converted_to_float32_silently() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    v64 = rng.standard_normal(DIM).astype(np.float64)
    idx.add(v64, _entry("f64"))
    assert len(idx) == 1
    # Query with float64 too — should not raise.
    results = idx.knn(v64, k=1)
    assert results[0].instance_id == "f64"
    assert results[0].distance == pytest.approx(0.0, abs=1e-4)


def test_add_batch_float64_input_converted() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    vecs64 = rng.standard_normal((4, DIM)).astype(np.float64)
    entries = [_entry(f"i{i}") for i in range(4)]
    idx.add_batch(vecs64, entries)
    assert len(idx) == 4


def test_wrong_dim_vector_raises_clear_error() -> None:
    idx = InstanceIndex()
    bad = np.zeros(DIM + 3, dtype=np.float32)
    with pytest.raises(ValueError, match="dim mismatch"):
        idx.add(bad, _entry("bad"))
    with pytest.raises(ValueError, match="dim mismatch"):
        idx.knn(bad, k=1)


def test_add_batch_size_mismatch_raises() -> None:
    idx = InstanceIndex()
    vecs = np.zeros((3, DIM), dtype=np.float32)
    entries = [_entry("a"), _entry("b")]
    with pytest.raises(ValueError, match="batch size mismatch"):
        idx.add_batch(vecs, entries)


def test_get_returns_entry_or_none() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    v = rng.standard_normal(DIM).astype(np.float32)
    e = _entry("findme", tier="benchmark", mps_path="/tmp/findme.mps")
    idx.add(v, e)

    got = idx.get("findme")
    assert got is not None
    assert got.instance_id == "findme"
    assert got.tier == "benchmark"
    assert got.metadata == {"mps_path": "/tmp/findme.mps"}

    assert idx.get("nonexistent") is None


def test_all_entries_returns_insertion_order() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    names = ["zeta", "alpha", "mu", "beta"]
    for name in names:
        idx.add(rng.standard_normal(DIM).astype(np.float32), _entry(name))
    assert [e.instance_id for e in idx.all_entries()] == names


def test_knn_k_larger_than_index_returns_all() -> None:
    idx = InstanceIndex()
    rng = np.random.default_rng(seed=42)
    for i in range(3):
        idx.add(rng.standard_normal(DIM).astype(np.float32), _entry(f"i{i}"))
    query = rng.standard_normal(DIM).astype(np.float32)
    results = idx.knn(query, k=10)
    assert len(results) == 3


def test_custom_dim() -> None:
    idx = InstanceIndex(dim=8)
    assert idx.dim == 8
    v = np.zeros(8, dtype=np.float32)
    idx.add(v, _entry("small"))
    assert len(idx) == 1
