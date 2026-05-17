"""Unit tests for `optimaze.harness.miplib_loader.MIPLIBLoader`."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from optimaze.harness.miplib_loader import MIPLIBInstance, MIPLIBLoader
from optimaze.retrieval.instance_index import IndexEntry


def _make_entry(
    name: str,
    tier: str,
    mps_path: Path,
    *,
    difficulty: str | None = "medium",
    tags: list[str] | None = None,
    file_size_bytes: int = 1024,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {"id": name, "name": name}
    if difficulty is not None:
        metadata["difficulty"] = difficulty
    if extra_metadata:
        metadata.update(extra_metadata)
    entry: dict[str, Any] = {
        "name": name,
        "mps_path": str(mps_path),
        "file_size_bytes": file_size_bytes,
        "metadata_yaml": metadata,
        "tier": tier,
    }
    if tags is not None:
        entry["tags"] = tags
    return entry


def _write_catalog(tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
    catalog_path = tmp_path / "miplib_catalog.json"
    catalog_path.write_text(json.dumps(entries))
    return catalog_path


def _touch_mps(tmp_path: Path, name: str) -> Path:
    p = tmp_path / f"{name}.mps.gz"
    p.write_bytes(b"\x00")
    return p


@pytest.fixture
def tiny_catalog(tmp_path: Path) -> Path:
    entries = [
        _make_entry("alpha", "dev", _touch_mps(tmp_path, "alpha"), difficulty="easy", tags=["t1"]),
        _make_entry("beta", "ci", _touch_mps(tmp_path, "beta"), difficulty="medium"),
        _make_entry(
            "gamma",
            "benchmark",
            _touch_mps(tmp_path, "gamma"),
            difficulty="hard",
            tags=["t2", "t3"],
            file_size_bytes=2048,
        ),
    ]
    return _write_catalog(tmp_path, entries)


def test_len_correct(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    assert len(loader) == 3


def test_all_returns_three_instances(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    insts = loader.all()
    assert len(insts) == 3
    assert all(isinstance(i, MIPLIBInstance) for i in insts)
    assert {i.name for i in insts} == {"alpha", "beta", "gamma"}


def test_iter_filter_by_tier_dev(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    dev = list(loader.iter(tier="dev"))
    assert len(dev) == 1
    assert dev[0].name == "alpha"
    assert dev[0].tier == "dev"


def test_iter_none_returns_all(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    assert len(list(loader.iter())) == 3
    assert len(list(loader.iter(tier=None))) == 3


def test_iter_invalid_tier_raises(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    with pytest.raises(ValueError, match="Unknown tier"):
        list(loader.iter(tier="bogus"))


def test_get_returns_instance(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    inst = loader.get("beta")
    assert inst is not None
    assert inst.name == "beta"
    assert inst.tier == "ci"


def test_get_unknown_returns_none(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    assert loader.get("does-not-exist") is None


def test_tiers_counts(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    assert loader.tiers() == {"dev": 1, "ci": 1, "benchmark": 1}


def test_by_difficulty_medium(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    medium = loader.by_difficulty("medium")
    assert [i.name for i in medium] == ["beta"]


def test_by_difficulty_no_match(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    assert loader.by_difficulty("trivial") == []


def test_by_difficulty_handles_missing_metadata(tmp_path: Path) -> None:
    entries = [
        _make_entry("a", "dev", _touch_mps(tmp_path, "a"), difficulty=None),
        _make_entry("b", "dev", _touch_mps(tmp_path, "b"), difficulty="easy"),
    ]
    catalog = _write_catalog(tmp_path, entries)
    loader = MIPLIBLoader(catalog)
    assert [i.name for i in loader.by_difficulty("easy")] == ["b"]
    assert loader.by_difficulty("medium") == []


def test_tags_default_to_empty(tmp_path: Path) -> None:
    entries = [_make_entry("notags", "dev", _touch_mps(tmp_path, "notags"), tags=None)]
    catalog = _write_catalog(tmp_path, entries)
    loader = MIPLIBLoader(catalog)
    inst = loader.get("notags")
    assert inst is not None
    assert inst.tags == []


def test_as_index_entries_shape(tiny_catalog: Path) -> None:
    loader = MIPLIBLoader(tiny_catalog)
    entries = loader.as_index_entries()
    assert len(entries) == 3
    by_id = {e.instance_id: e for e in entries}
    assert isinstance(by_id["alpha"], IndexEntry)
    assert by_id["alpha"].tier == "dev"
    assert by_id["alpha"].metadata["difficulty"] == "easy"
    assert by_id["alpha"].metadata["tags"] == ["t1"]
    assert by_id["alpha"].metadata["file_size_bytes"] == 1024
    assert by_id["alpha"].metadata["mps_path"].endswith("alpha.mps.gz")
    assert by_id["gamma"].metadata["file_size_bytes"] == 2048
    assert by_id["gamma"].metadata["difficulty"] == "hard"


def test_missing_mps_path_excluded_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    entries = [
        _make_entry("present", "dev", _touch_mps(tmp_path, "present")),
        _make_entry("ghost", "ci", tmp_path / "ghost.mps.gz"),
    ]
    catalog = _write_catalog(tmp_path, entries)
    with caplog.at_level(logging.WARNING, logger="optimaze.harness.miplib_loader"):
        loader = MIPLIBLoader(catalog)
    assert len(loader) == 1
    assert loader.get("ghost") is None
    assert loader.get("present") is not None
    assert any("ghost" in rec.getMessage() for rec in caplog.records)
    assert any("excluded" in rec.getMessage() for rec in caplog.records)


def test_unknown_tier_raises(tmp_path: Path) -> None:
    entries = [_make_entry("x", "weird", _touch_mps(tmp_path, "x"))]
    catalog = _write_catalog(tmp_path, entries)
    with pytest.raises(ValueError, match="unknown tier"):
        MIPLIBLoader(catalog)


def test_missing_required_field_raises(tmp_path: Path) -> None:
    entry = _make_entry("x", "dev", _touch_mps(tmp_path, "x"))
    del entry["file_size_bytes"]
    catalog = _write_catalog(tmp_path, [entry])
    with pytest.raises(ValueError, match="file_size_bytes"):
        MIPLIBLoader(catalog)


def test_catalog_file_missing_raises_helpful(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(FileNotFoundError, match="MIPLIB catalog not found"):
        MIPLIBLoader(missing)


def test_catalog_must_be_list(tmp_path: Path) -> None:
    catalog = tmp_path / "miplib_catalog.json"
    catalog.write_text(json.dumps({"not": "a list"}))
    with pytest.raises(ValueError, match="JSON array"):
        MIPLIBLoader(catalog)


@pytest.mark.slow
def test_real_catalog_counts_match_summary() -> None:
    catalog_path = Path("data/miplib_catalog.json")
    if not catalog_path.exists():
        pytest.skip("real catalog not present at data/miplib_catalog.json")
    loader = MIPLIBLoader(catalog_path)
    counts = loader.tiers()
    assert counts["dev"] == 10
    assert counts["ci"] == 50
    assert counts["benchmark"] == 180
    assert len(loader) == 240
