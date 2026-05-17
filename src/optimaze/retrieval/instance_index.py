"""faiss-backed k-NN index over historical MIPLIB instance embeddings.

Stores `InstanceEmbedder.DIM`-dimensional float32 vectors with parallel
metadata, persisted as an (index.faiss + metadata.json) pair on disk.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from optimaze.features.instance_embedder import InstanceEmbedder


@dataclass
class IndexEntry:
    instance_id: str
    tier: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class KNNResult:
    instance_id: str
    distance: float
    entry: IndexEntry


class InstanceIndex:
    """faiss IndexFlatL2 over InstanceEmbedder.DIM-dimensional vectors."""

    DIM: int = InstanceEmbedder.DIM

    def __init__(self, dim: int | None = None) -> None:
        self._dim: int = dim if dim is not None else InstanceEmbedder.DIM
        self._entries: list[IndexEntry] = []
        self._index = self._new_index(self._dim)

    @staticmethod
    def _new_index(dim: int) -> Any:
        import faiss

        return faiss.IndexFlatL2(dim)

    @property
    def dim(self) -> int:
        return self._dim

    def _coerce(self, vec: np.ndarray, expected_n: int | None = None) -> np.ndarray:
        arr = np.asarray(vec)
        if arr.ndim == 1:
            if arr.shape[0] != self._dim:
                raise ValueError(
                    f"vector dim mismatch: expected ({self._dim},), got {arr.shape}"
                )
            arr = arr.reshape(1, self._dim)
        elif arr.ndim == 2:
            if arr.shape[1] != self._dim:
                raise ValueError(
                    f"vector dim mismatch: expected (N, {self._dim}), got {arr.shape}"
                )
        else:
            raise ValueError(f"expected 1-D or 2-D array, got {arr.ndim}-D")
        if expected_n is not None and arr.shape[0] != expected_n:
            raise ValueError(
                f"batch size mismatch: vecs has {arr.shape[0]} rows, expected {expected_n}"
            )
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        return arr

    def add(self, vec: np.ndarray, entry: IndexEntry) -> None:
        arr = self._coerce(vec)
        self._index.add(arr)
        self._entries.append(entry)

    def add_batch(self, vecs: np.ndarray, entries: list[IndexEntry]) -> None:
        arr = self._coerce(vecs, expected_n=len(entries))
        self._index.add(arr)
        self._entries.extend(entries)

    def knn(
        self, vec: np.ndarray, k: int = 5, exclude_id: str | None = None
    ) -> list[KNNResult]:
        arr = self._coerce(vec)
        if k <= 0 or len(self._entries) == 0:
            return []
        request_k = k + 1 if exclude_id is not None else k
        request_k = min(request_k, len(self._entries))
        distances, indices = self._index.search(arr, request_k)
        results: list[KNNResult] = []
        for dist, idx in zip(distances[0], indices[0], strict=False):
            if idx < 0:
                continue
            entry = self._entries[idx]
            if exclude_id is not None and entry.instance_id == exclude_id:
                continue
            results.append(
                KNNResult(instance_id=entry.instance_id, distance=float(dist), entry=entry)
            )
            if len(results) == k:
                break
        return results

    def knn_with_exclude(
        self, vec: np.ndarray, k: int = 5, exclude_id: str | None = None
    ) -> list[KNNResult]:
        return self.knn(vec, k=k, exclude_id=exclude_id)

    def __len__(self) -> int:
        return len(self._entries)

    def save(self, path: Path) -> None:
        import faiss

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        payload = {
            "dim": self._dim,
            "entries": [asdict(e) for e in self._entries],
        }
        (path / "metadata.json").write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: Path) -> InstanceIndex:
        import faiss

        path = Path(path)
        index_path = path / "index.faiss"
        meta_path = path / "metadata.json"
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"InstanceIndex files not found at {path} "
                f"(expected index.faiss and metadata.json)"
            )
        payload = json.loads(meta_path.read_text())
        dim = int(payload.get("dim", InstanceEmbedder.DIM))
        instance = cls(dim=dim)
        instance._index = faiss.read_index(str(index_path))
        instance._entries = [
            IndexEntry(
                instance_id=e["instance_id"],
                tier=e["tier"],
                metadata=e.get("metadata", {}),
            )
            for e in payload.get("entries", [])
        ]
        if instance._index.d != dim:
            raise ValueError(
                f"loaded faiss index dim ({instance._index.d}) does not match metadata ({dim})"
            )
        return instance

    def all_entries(self) -> list[IndexEntry]:
        return list(self._entries)

    def get(self, instance_id: str) -> IndexEntry | None:
        for entry in self._entries:
            if entry.instance_id == instance_id:
                return entry
        return None
