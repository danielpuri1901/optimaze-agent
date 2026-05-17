"""Loader for the MIPLIB catalog produced by the harness builder.

Reads `data/miplib_catalog.json` and exposes a filtered iteration API over
MIPLIB instances, along with adapters into `optimaze.retrieval.instance_index`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from optimaze.retrieval.instance_index import IndexEntry

logger = logging.getLogger(__name__)

_VALID_TIERS: frozenset[str] = frozenset({"dev", "ci", "benchmark"})
_REQUIRED_FIELDS: tuple[str, ...] = (
    "name",
    "mps_path",
    "tier",
    "file_size_bytes",
    "metadata_yaml",
)


@dataclass
class MIPLIBInstance:
    name: str
    mps_path: Path
    tier: str
    file_size_bytes: int
    tags: list[str]
    metadata: dict[str, Any]


class MIPLIBLoader:
    """Loads from `data/miplib_catalog.json` and exposes filtered iteration."""

    def __init__(self, catalog_path: Path | None = None) -> None:
        if catalog_path is None:
            catalog_path = Path.cwd() / "data" / "miplib_catalog.json"
        catalog_path = Path(catalog_path)
        if not catalog_path.exists():
            raise FileNotFoundError(
                f"MIPLIB catalog not found at {catalog_path}. "
                "Run the catalog builder (Phase 1 harness) or pass an explicit "
                "catalog_path to MIPLIBLoader."
            )
        self._catalog_path = catalog_path
        self._instances: list[MIPLIBInstance] = self._load_and_validate(catalog_path)

    @staticmethod
    def _load_and_validate(catalog_path: Path) -> list[MIPLIBInstance]:
        raw = json.loads(catalog_path.read_text())
        if not isinstance(raw, list):
            raise ValueError(
                f"Catalog at {catalog_path} must be a JSON array, got {type(raw).__name__}"
            )

        instances: list[MIPLIBInstance] = []
        missing = 0
        for i, entry in enumerate(raw):
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Catalog entry #{i} in {catalog_path} is not an object: {entry!r}"
                )
            for field_name in _REQUIRED_FIELDS:
                if field_name not in entry:
                    raise ValueError(
                        f"Catalog entry #{i} ({entry.get('name', '<unnamed>')}) "
                        f"in {catalog_path} is missing required field '{field_name}'"
                    )
            tier = entry["tier"]
            if tier not in _VALID_TIERS:
                raise ValueError(
                    f"Catalog entry '{entry['name']}' in {catalog_path} has unknown "
                    f"tier '{tier}'; expected one of {sorted(_VALID_TIERS)}"
                )
            mps_path = Path(entry["mps_path"])
            if not mps_path.exists():
                missing += 1
                logger.warning(
                    "MIPLIB instance %s: mps_path does not exist (%s); excluding from loader",
                    entry["name"],
                    mps_path,
                )
                continue
            metadata = entry["metadata_yaml"]
            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Catalog entry '{entry['name']}' in {catalog_path} has "
                    f"non-dict metadata_yaml ({type(metadata).__name__})"
                )
            tags = entry.get("tags") or []
            if not isinstance(tags, list):
                raise ValueError(
                    f"Catalog entry '{entry['name']}' in {catalog_path} has "
                    f"non-list tags ({type(tags).__name__})"
                )
            instances.append(
                MIPLIBInstance(
                    name=entry["name"],
                    mps_path=mps_path,
                    tier=tier,
                    file_size_bytes=int(entry["file_size_bytes"]),
                    tags=list(tags),
                    metadata=metadata,
                )
            )

        if missing:
            logger.warning(
                "MIPLIBLoader: %d/%d instances excluded due to missing mps files",
                missing,
                len(raw),
            )
        return instances

    def __len__(self) -> int:
        return len(self._instances)

    def all(self) -> list[MIPLIBInstance]:
        return list(self._instances)

    def iter(self, tier: str | None = None) -> Iterator[MIPLIBInstance]:
        if tier is not None and tier not in _VALID_TIERS:
            raise ValueError(
                f"Unknown tier '{tier}'; expected one of {sorted(_VALID_TIERS)} or None"
            )
        for inst in self._instances:
            if tier is None or inst.tier == tier:
                yield inst

    def get(self, name: str) -> MIPLIBInstance | None:
        for inst in self._instances:
            if inst.name == name:
                return inst
        return None

    def tiers(self) -> dict[str, int]:
        counts: dict[str, int] = {t: 0 for t in _VALID_TIERS}
        for inst in self._instances:
            counts[inst.tier] += 1
        return counts

    def by_difficulty(self, difficulty: str) -> list[MIPLIBInstance]:
        return [inst for inst in self._instances if inst.metadata.get("difficulty") == difficulty]

    def as_index_entries(self) -> list[IndexEntry]:
        return [
            IndexEntry(
                instance_id=inst.name,
                tier=inst.tier,
                metadata={
                    "mps_path": str(inst.mps_path),
                    "file_size_bytes": inst.file_size_bytes,
                    "difficulty": inst.metadata.get("difficulty"),
                    "tags": list(inst.tags),
                },
            )
            for inst in self._instances
        ]
