"""Offline builder for the instance retrieval index + feature normalizer.

Embeds every catalog instance, fits the z-score normalizer over the corpus, and
persists a faiss k-NN index plus the normalizer. Without this step the online
tuner loads an empty index and embeds with the identity (un-normalized) transform,
so cold-start retrieval never fires and distances are dominated by instance size.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from optimaze.features.constraint_graph import (
    ConstraintGraphFeatures,
    extract_features_from_mps,
)
from optimaze.features.instance_embedder import InstanceEmbedder
from optimaze.retrieval.instance_index import IndexEntry, InstanceIndex

if TYPE_CHECKING:
    from optimaze.harness.miplib_loader import MIPLIBInstance, MIPLIBLoader


@dataclass
class IndexBuildResult:
    n_instances: int
    n_skipped: int
    index_dir: Path
    normalizer_path: Path


def build_instance_index(
    loader: MIPLIBLoader,
    index_dir: Path,
    normalizer_path: Path,
    *,
    tier: str | None = None,
    extract_fn: Callable[[Path], ConstraintGraphFeatures] = extract_features_from_mps,
    embedder: InstanceEmbedder | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> IndexBuildResult:
    """Embed each instance, fit + save the normalizer, and build + save the index.

    `extract_fn` is injectable so tests can supply synthetic features without a
    Gurobi license. Instances whose features cannot be extracted are skipped.
    """
    embedder = embedder if embedder is not None else InstanceEmbedder()
    instances = list(loader.iter(tier=tier)) if tier else list(loader.all())
    if not instances:
        raise ValueError(f"no instances to index (tier={tier!r})")

    features: list[ConstraintGraphFeatures] = []
    kept: list[MIPLIBInstance] = []
    skipped = 0
    for inst in instances:
        if on_progress is not None:
            on_progress(inst.name)
        try:
            features.append(extract_fn(inst.mps_path))
            kept.append(inst)
        except Exception:
            skipped += 1
    if not kept:
        raise ValueError("feature extraction failed for every instance")

    # Fit the normalizer on the corpus first, then embed (so vectors are z-scored).
    embedder.fit_normalizer(features)
    normalizer_path = Path(normalizer_path)
    embedder.save_normalizer(normalizer_path)

    vectors = np.stack([embedder.embed(f) for f in features]).astype(np.float32)
    index = InstanceIndex(dim=embedder.DIM)
    entries = [
        IndexEntry(
            instance_id=inst.name,
            tier=inst.tier,
            metadata={"mps_path": str(inst.mps_path)},
        )
        for inst in kept
    ]
    index.add_batch(vectors, entries)
    index_dir = Path(index_dir)
    index.save(index_dir)

    return IndexBuildResult(
        n_instances=len(kept),
        n_skipped=skipped,
        index_dir=index_dir,
        normalizer_path=normalizer_path,
    )


__all__ = ["IndexBuildResult", "build_instance_index"]
