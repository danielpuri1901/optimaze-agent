"""Persistent record of every trial run."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

_DESCENDING_METRICS = frozenset({"objective"})


@dataclass
class TrialOutcome:
    """One trial result for a (config, instance) pair."""

    trial_id: str
    instance_id: str
    config: dict[str, Any]
    config_hash: str
    solve_time_s: float
    objective: float | None
    gap: float | None
    bb_nodes: int | None
    status: int
    hit_time_limit: bool
    error: str | None
    started_at: datetime
    duration_wall_s: float
    log_path: str | None
    rationale: str | None


def _schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("trial_id", pa.string()),
            pa.field("instance_id", pa.string()),
            pa.field("config_json", pa.string()),
            pa.field("config_hash", pa.string()),
            pa.field("solve_time_s", pa.float64()),
            pa.field("objective", pa.float64()),
            pa.field("gap", pa.float64()),
            pa.field("bb_nodes", pa.int64()),
            pa.field("status", pa.int32()),
            pa.field("hit_time_limit", pa.bool_()),
            pa.field("error", pa.string()),
            pa.field("started_at", pa.timestamp("us", tz="UTC")),
            pa.field("duration_wall_s", pa.float64()),
            pa.field("log_path", pa.string()),
            pa.field("rationale", pa.string()),
        ]
    )


def _ensure_aware(ts: datetime) -> datetime:
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)


def _outcome_to_row(o: TrialOutcome) -> dict[str, Any]:
    return {
        "trial_id": o.trial_id,
        "instance_id": o.instance_id,
        "config_json": json.dumps(o.config, sort_keys=True, default=str),
        "config_hash": o.config_hash,
        "solve_time_s": o.solve_time_s,
        "objective": o.objective,
        "gap": o.gap,
        "bb_nodes": o.bb_nodes,
        "status": o.status,
        "hit_time_limit": o.hit_time_limit,
        "error": o.error,
        "started_at": _ensure_aware(o.started_at),
        "duration_wall_s": o.duration_wall_s,
        "log_path": o.log_path,
        "rationale": o.rationale,
    }


def _row_to_outcome(row: dict[str, Any]) -> TrialOutcome:
    started = row["started_at"]
    if isinstance(started, str):
        started = datetime.fromisoformat(started)
    started = _ensure_aware(started)
    return TrialOutcome(
        trial_id=row["trial_id"],
        instance_id=row["instance_id"],
        config=json.loads(row["config_json"]),
        config_hash=row["config_hash"],
        solve_time_s=float(row["solve_time_s"]),
        objective=None if row.get("objective") is None else float(row["objective"]),
        gap=None if row.get("gap") is None else float(row["gap"]),
        bb_nodes=None if row.get("bb_nodes") is None else int(row["bb_nodes"]),
        status=int(row["status"]),
        hit_time_limit=bool(row["hit_time_limit"]),
        error=row.get("error"),
        started_at=started,
        duration_wall_s=float(row["duration_wall_s"]),
        log_path=row.get("log_path"),
        rationale=row.get("rationale"),
    )


def _jsonl_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return _ensure_aware(obj).isoformat()
    raise TypeError(f"Not JSON serializable: {type(obj)!r}")


@dataclass
class _StoreState:
    cache: list[TrialOutcome] = field(default_factory=list)


class TrialStore:
    """Append-only trial archive with Parquet backing + live JSONL spool."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._state = _StoreState()
        if self._path is not None:
            self._path.mkdir(parents=True, exist_ok=True)
            self._load_existing()

    @property
    def parquet_path(self) -> Path | None:
        return None if self._path is None else self._path / "outcomes.parquet"

    @property
    def jsonl_path(self) -> Path | None:
        return None if self._path is None else self._path / "live.jsonl"

    def _load_existing(self) -> None:
        # Rebuild in-memory cache from durable storage so query() works pre-flush.
        loaded: list[TrialOutcome] = []
        pq_path = self.parquet_path
        if pq_path is not None and pq_path.exists():
            table = pq.read_table(pq_path, schema=_schema())
            for row in table.to_pylist():
                loaded.append(_row_to_outcome(row))
        jl_path = self.jsonl_path
        if jl_path is not None and jl_path.exists():
            with jl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)
                    loaded.append(_row_to_outcome(raw))
        self._state.cache = loaded

    def record(self, outcome: TrialOutcome) -> None:
        """Persist a trial outcome (memory + JSONL spool)."""
        with self._lock:
            self._state.cache.append(outcome)
            jl_path = self.jsonl_path
            if jl_path is not None:
                row = _outcome_to_row(outcome)
                with jl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=_jsonl_default) + "\n")

    def flush(self) -> None:
        """Merge live JSONL into archival Parquet, then truncate JSONL."""
        with self._lock:
            jl_path = self.jsonl_path
            pq_path = self.parquet_path
            if jl_path is None or pq_path is None:
                return
            spooled: list[dict[str, Any]] = []
            if jl_path.exists():
                with jl_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            spooled.append(json.loads(line))
            if not spooled and not pq_path.exists():
                jl_path.unlink(missing_ok=True)
                return
            existing_rows: list[dict[str, Any]] = []
            if pq_path.exists():
                existing_rows = pq.read_table(pq_path, schema=_schema()).to_pylist()
            merged: list[dict[str, Any]] = []
            seen: set[str] = set()
            for row in [*existing_rows, *spooled]:
                tid = row["trial_id"]
                if tid in seen:
                    continue
                seen.add(tid)
                if isinstance(row.get("started_at"), str):
                    row["started_at"] = _ensure_aware(datetime.fromisoformat(row["started_at"]))
                merged.append(row)
            table = pa.Table.from_pylist(merged, schema=_schema())
            pq.write_table(table, pq_path)
            jl_path.unlink(missing_ok=True)

    def query(
        self,
        instance_id: str | None = None,
        since: datetime | None = None,
    ) -> list[TrialOutcome]:
        """Return outcomes filtered by instance and start time."""
        since_norm = _ensure_aware(since) if since is not None else None
        with self._lock:
            results: list[TrialOutcome] = []
            for o in self._state.cache:
                if instance_id is not None and o.instance_id != instance_id:
                    continue
                if since_norm is not None and _ensure_aware(o.started_at) < since_norm:
                    continue
                results.append(o)
            return results

    def best_for_instance(
        self,
        instance_id: str,
        k: int = 3,
        metric: str = "solve_time_s",
    ) -> list[TrialOutcome]:
        """Return top-k trials for an instance by metric (asc for time, desc for objective)."""
        with self._lock:
            candidates = [
                o
                for o in self._state.cache
                if o.instance_id == instance_id and getattr(o, metric, None) is not None
            ]
        descending = metric in _DESCENDING_METRICS
        candidates.sort(key=lambda o: getattr(o, metric), reverse=descending)
        return candidates[:k]

    def all_outcomes(self) -> list[TrialOutcome]:
        """Snapshot of every recorded outcome."""
        with self._lock:
            return list(self._state.cache)

    def to_dataset(self) -> pa.Table:
        """Flat Arrow table of all outcomes for DatasetBuilder."""
        with self._lock:
            rows = [_outcome_to_row(o) for o in self._state.cache]
        return pa.Table.from_pylist(rows, schema=_schema())

    def stats(self) -> dict[str, Any]:
        """Counts grouped by total / status / instance."""
        with self._lock:
            outcomes = list(self._state.cache)
        by_status: dict[int, int] = {}
        by_instance: dict[str, int] = {}
        for o in outcomes:
            by_status[o.status] = by_status.get(o.status, 0) + 1
            by_instance[o.instance_id] = by_instance.get(o.instance_id, 0) + 1
        return {
            "total": len(outcomes),
            "by_status": by_status,
            "by_instance": by_instance,
        }


__all__ = ["TrialOutcome", "TrialStore"]


def _outcome_asdict(o: TrialOutcome) -> dict[str, Any]:  # pragma: no cover - reserved for callers
    return asdict(o)
