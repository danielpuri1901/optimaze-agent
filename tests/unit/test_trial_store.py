"""Unit tests for TrialStore."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from optimaze.core.trial_store import TrialOutcome, TrialStore


def _make_outcome(
    *,
    instance_id: str = "miplib/air05",
    solve_time_s: float = 1.0,
    objective: float | None = 100.0,
    status: int = 2,
    started_at: datetime | None = None,
    config: dict | None = None,
    hit_time_limit: bool = False,
    error: str | None = None,
) -> TrialOutcome:
    return TrialOutcome(
        trial_id=uuid.uuid4().hex,
        instance_id=instance_id,
        config=config or {"Method": 2, "MIPFocus": 1, "Heuristics": 0.25},
        config_hash="cfg-" + uuid.uuid4().hex[:8],
        solve_time_s=solve_time_s,
        objective=objective,
        gap=0.0,
        bb_nodes=42,
        status=status,
        hit_time_limit=hit_time_limit,
        error=error,
        started_at=started_at or datetime.now(timezone.utc),
        duration_wall_s=solve_time_s + 0.1,
        log_path=None,
        rationale="warm prior",
    )


def test_record_and_query_round_trip_in_memory() -> None:
    store = TrialStore(path=None)
    o = _make_outcome()
    store.record(o)

    results = store.query(instance_id=o.instance_id)
    assert len(results) == 1
    got = results[0]
    assert got.trial_id == o.trial_id
    assert got.config == o.config
    assert got.solve_time_s == o.solve_time_s


def test_record_and_query_round_trip_on_disk(tmp_path: Path) -> None:
    store = TrialStore(path=tmp_path)
    o = _make_outcome()
    store.record(o)

    assert store.jsonl_path is not None
    assert store.jsonl_path.exists()

    reopened = TrialStore(path=tmp_path)
    results = reopened.query()
    assert len(results) == 1
    assert results[0].trial_id == o.trial_id
    assert results[0].config == o.config


def test_flush_merges_jsonl_into_parquet(tmp_path: Path) -> None:
    store = TrialStore(path=tmp_path)
    outcomes = [_make_outcome(solve_time_s=float(i)) for i in range(3)]
    for o in outcomes:
        store.record(o)

    assert store.jsonl_path is not None
    assert store.jsonl_path.exists()

    store.flush()

    assert store.parquet_path is not None
    assert store.parquet_path.exists()
    assert not store.jsonl_path.exists()

    table = pq.read_table(store.parquet_path)
    assert table.num_rows == 3

    reopened = TrialStore(path=tmp_path)
    assert len(reopened.all_outcomes()) == 3


def test_flush_dedups_existing_parquet_rows(tmp_path: Path) -> None:
    store = TrialStore(path=tmp_path)
    o = _make_outcome()
    store.record(o)
    store.flush()

    store2 = TrialStore(path=tmp_path)
    store2.record(o)
    store2.flush()

    table = pq.read_table(store2.parquet_path)  # type: ignore[arg-type]
    assert table.num_rows == 1


def test_best_for_instance_ascending_solve_time() -> None:
    store = TrialStore(path=None)
    for t in [3.0, 1.0, 2.0, 5.0]:
        store.record(_make_outcome(solve_time_s=t))

    top = store.best_for_instance("miplib/air05", k=3, metric="solve_time_s")
    assert [o.solve_time_s for o in top] == [1.0, 2.0, 3.0]


def test_best_for_instance_descending_objective() -> None:
    store = TrialStore(path=None)
    for obj in [10.0, 50.0, 20.0, 100.0]:
        store.record(_make_outcome(objective=obj))

    top = store.best_for_instance("miplib/air05", k=2, metric="objective")
    assert [o.objective for o in top] == [100.0, 50.0]


def test_best_for_instance_skips_none_metric() -> None:
    store = TrialStore(path=None)
    store.record(_make_outcome(objective=None))
    store.record(_make_outcome(objective=7.0))

    top = store.best_for_instance("miplib/air05", k=5, metric="objective")
    assert len(top) == 1
    assert top[0].objective == 7.0


def test_query_filters_by_instance_id() -> None:
    store = TrialStore(path=None)
    store.record(_make_outcome(instance_id="A"))
    store.record(_make_outcome(instance_id="B"))
    store.record(_make_outcome(instance_id="A"))

    a = store.query(instance_id="A")
    b = store.query(instance_id="B")
    assert len(a) == 2
    assert len(b) == 1
    assert all(o.instance_id == "A" for o in a)


def test_query_filters_by_since() -> None:
    store = TrialStore(path=None)
    now = datetime.now(timezone.utc)
    old = _make_outcome(started_at=now - timedelta(hours=2))
    fresh = _make_outcome(started_at=now)
    store.record(old)
    store.record(fresh)

    cutoff = now - timedelta(minutes=30)
    recent = store.query(since=cutoff)
    assert len(recent) == 1
    assert recent[0].trial_id == fresh.trial_id


def test_query_accepts_naive_datetime() -> None:
    store = TrialStore(path=None)
    aware_now = datetime.now(timezone.utc)
    naive_start = aware_now.replace(tzinfo=None) - timedelta(minutes=10)
    store.record(_make_outcome(started_at=naive_start))

    cutoff_naive = aware_now.replace(tzinfo=None) - timedelta(hours=1)
    assert len(store.query(since=cutoff_naive)) == 1


def test_stats_reports_counts() -> None:
    store = TrialStore(path=None)
    store.record(_make_outcome(instance_id="A", status=2))
    store.record(_make_outcome(instance_id="A", status=9, hit_time_limit=True))
    store.record(_make_outcome(instance_id="B", status=2))

    stats = store.stats()
    assert stats["total"] == 3
    assert stats["by_status"] == {2: 2, 9: 1}
    assert stats["by_instance"] == {"A": 2, "B": 1}


def test_empty_store_does_not_crash(tmp_path: Path) -> None:
    store = TrialStore(path=tmp_path)
    assert store.query() == []
    assert store.query(instance_id="missing") == []
    assert store.best_for_instance("missing") == []
    assert store.all_outcomes() == []
    stats = store.stats()
    assert stats == {"total": 0, "by_status": {}, "by_instance": {}}
    table = store.to_dataset()
    assert table.num_rows == 0
    store.flush()


def test_to_dataset_returns_flat_arrow_table() -> None:
    store = TrialStore(path=None)
    store.record(_make_outcome(config={"Method": 1}))
    store.record(_make_outcome(config={"Method": 3, "Cuts": 2}))

    table = store.to_dataset()
    assert table.num_rows == 2
    cols = set(table.column_names)
    assert "config_json" in cols
    assert "config" not in cols
    assert "trial_id" in cols
    assert "started_at" in cols


def test_concurrent_writes_preserve_all_records(tmp_path: Path) -> None:
    store = TrialStore(path=tmp_path)
    n_threads = 10
    per_thread = 10

    def worker() -> None:
        for _ in range(per_thread):
            store.record(_make_outcome())

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(store.all_outcomes()) == n_threads * per_thread

    with store.jsonl_path.open("r", encoding="utf-8") as f:  # type: ignore[union-attr]
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    assert len(lines) == n_threads * per_thread

    store.flush()
    table = pq.read_table(store.parquet_path)  # type: ignore[arg-type]
    assert table.num_rows == n_threads * per_thread


@pytest.mark.parametrize("use_disk", [False, True])
def test_modes_both_supported(use_disk: bool, tmp_path: Path) -> None:
    store = TrialStore(path=tmp_path if use_disk else None)
    store.record(_make_outcome())
    assert len(store.all_outcomes()) == 1
    if use_disk:
        assert store.jsonl_path is not None and store.jsonl_path.exists()
    else:
        assert store.jsonl_path is None
