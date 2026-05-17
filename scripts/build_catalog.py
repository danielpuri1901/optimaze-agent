#!/usr/bin/env python3
"""Build MIPLIB catalog JSON + summary markdown.

Scans the optimization-library MIP problems directory, parses each metadata.yaml,
resolves the matching .mps.gz, assigns a tier (dev/ci/benchmark), and emits:
  - data/miplib_catalog.json
  - data/CATALOG_SUMMARY.md
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import yaml

SRC_DIR = Path(
    "/Users/danielpuri/Desktop/Optimization/optimization-library/problems/mixed-integer-programming"
)
OUT_DIR = Path("/Users/danielpuri/Desktop/Optimization/gurobi optimisation agent/data")
CATALOG_JSON = OUT_DIR / "miplib_catalog.json"
SUMMARY_MD = OUT_DIR / "CATALOG_SUMMARY.md"

DEV_COUNT = 10
CI_COUNT = 50


def normalize_tags(meta: dict) -> list[str]:
    tags: list[str] = []
    for key in ("difficulty", "problem_type", "domain", "source"):
        v = meta.get(key)
        if isinstance(v, str) and v:
            tags.append(v.lower())
    origin = meta.get("origin")
    if isinstance(origin, str):
        tags.append(origin.lower())
        # family: first token of origin (e.g. "MIPLIB", "Google")
        tags.append(origin.split()[0].lower())
    # explicit benchmark marker if origin contains 'miplib' and 'benchmark' tag
    if isinstance(origin, str) and "miplib" in origin.lower():
        tags.append("miplib")
    return sorted(set(tags))


def scan() -> tuple[list[dict], list[str]]:
    entries: list[dict] = []
    anomalies: list[str] = []
    for sub in sorted(SRC_DIR.iterdir()):
        if not sub.is_dir():
            continue
        meta_path = sub / "metadata.yaml"
        if not meta_path.exists():
            anomalies.append(f"{sub.name}: no metadata.yaml")
            continue
        try:
            meta = yaml.safe_load(meta_path.read_text()) or {}
        except yaml.YAMLError as e:
            anomalies.append(f"{sub.name}: yaml parse error: {e}")
            continue

        # Resolve .mps.gz. Prefer metadata.filename, else look for any *.mps.gz.
        mps_file: Path | None = None
        fn = meta.get("filename")
        if isinstance(fn, str):
            cand = sub / fn
            if cand.exists():
                mps_file = cand
        if mps_file is None:
            for cand in sub.glob("*.mps.gz"):
                mps_file = cand
                break
        if mps_file is None:
            anomalies.append(f"{sub.name}: no .mps.gz file")
            continue

        entries.append(
            {
                "name": meta.get("name") or sub.name,
                "mps_path": str(mps_file.resolve()),
                "file_size_bytes": mps_file.stat().st_size,
                "metadata_yaml": meta,
                "tags": normalize_tags(meta),
                "tier": None,  # filled later
            }
        )
    return entries, anomalies


def assign_tiers(entries: list[dict]) -> None:
    """Each instance belongs to exactly one tier.

    Order of precedence per spec:
      dev = 10 smallest, prefer 'easy' tag
      ci  = up to 50 'easy' (else 50 smallest of remaining)
      benchmark = everything else (or official benchmark tag if present)
    Since the metadata has no 'easy' tag in this corpus, dev/ci fall back to
    smallest-by-size selection from remaining pool.
    """
    by_size = sorted(entries, key=lambda e: e["file_size_bytes"])

    easy_pool = [e for e in by_size if "easy" in e["tags"]]
    benchmark_tagged = [e for e in entries if "benchmark" in e["tags"]]

    chosen: set[str] = set()

    # dev: 10 smallest with 'easy' if available, else 10 smallest overall
    dev_pool = easy_pool if len(easy_pool) >= DEV_COUNT else by_size
    dev = dev_pool[:DEV_COUNT]
    for e in dev:
        e["tier"] = "dev"
        chosen.add(e["name"])

    # ci: ~50 'easy' not already chosen, else 50 smallest of remaining
    remaining = [e for e in by_size if e["name"] not in chosen]
    easy_remaining = [e for e in remaining if "easy" in e["tags"]]
    ci_pool = easy_remaining if len(easy_remaining) >= CI_COUNT else remaining
    ci = ci_pool[:CI_COUNT]
    for e in ci:
        e["tier"] = "ci"
        chosen.add(e["name"])

    # benchmark: rest (if any have explicit 'benchmark' tag and aren't already
    # placed, they end up here anyway)
    for e in entries:
        if e["tier"] is None:
            e["tier"] = "benchmark"


def write_summary(entries: list[dict], anomalies: list[str]) -> None:
    sizes_mb = [e["file_size_bytes"] / 1_000_000 for e in entries]
    tier_counts = Counter(e["tier"] for e in entries)
    tag_counts = Counter(t for e in entries for t in e["tags"])
    family_counts = Counter(
        e["metadata_yaml"].get("problem_type", "unknown") for e in entries
    )
    origin_counts = Counter(
        e["metadata_yaml"].get("origin", "unknown") for e in entries
    )

    def pct(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        s = sorted(values)
        k = max(0, min(len(s) - 1, int(round((len(s) - 1) * p))))
        return s[k]

    lines: list[str] = []
    lines.append("# MIPLIB Catalog Summary")
    lines.append("")
    lines.append(f"- Total instances: **{len(entries)}**")
    lines.append(f"- Source dir: `{SRC_DIR}`")
    lines.append("")
    lines.append("## Tier breakdown")
    for tier in ("dev", "ci", "benchmark"):
        lines.append(f"- {tier}: {tier_counts.get(tier, 0)}")
    lines.append("")
    lines.append("## File size distribution (MB)")
    if sizes_mb:
        lines.append(f"- min: {min(sizes_mb):.3f}")
        lines.append(f"- median: {statistics.median(sizes_mb):.3f}")
        lines.append(f"- p90: {pct(sizes_mb, 0.9):.3f}")
        lines.append(f"- max: {max(sizes_mb):.3f}")
    lines.append("")
    lines.append("## Top 20 tags")
    for tag, n in tag_counts.most_common(20):
        lines.append(f"- {tag}: {n}")
    lines.append("")
    lines.append("## Problem-family distribution (problem_type)")
    for fam, n in family_counts.most_common():
        lines.append(f"- {fam}: {n}")
    lines.append("")
    lines.append("## Origin distribution")
    for o, n in origin_counts.most_common():
        lines.append(f"- {o}: {n}")
    lines.append("")
    lines.append("## Anomalies / unparseable entries")
    if anomalies:
        for a in anomalies:
            lines.append(f"- {a}")
    else:
        lines.append("- none")
    lines.append("")
    SUMMARY_MD.write_text("\n".join(lines))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries, anomalies = scan()
    assign_tiers(entries)
    CATALOG_JSON.write_text(json.dumps(entries, indent=2, default=str))
    write_summary(entries, anomalies)
    print(f"Wrote {CATALOG_JSON} ({len(entries)} entries)")
    print(f"Wrote {SUMMARY_MD}")
    print(f"Anomalies: {len(anomalies)}")


if __name__ == "__main__":
    main()
