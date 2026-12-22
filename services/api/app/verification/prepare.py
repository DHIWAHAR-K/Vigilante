"""Leakage-safe dataset preparation for the approved VitaminC files.

Rows are grouped into connected components over case ID, article page and
normalized pair. A component that touches more than one official partition is
quarantined. Development components are divided between checkpoint selection
and calibration, so no family straddles the two.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.verification import LABELS, VerificationError
from app.verification.pairs import Pair, map_upstream_label, normalize

PARTITIONS = ("train", "dev", "test")
REQUIRED_FIELDS = ("unique_id", "case_id", "claim", "evidence", "label", "page")


@dataclass(frozen=True)
class Row:
    partition: str
    unique_id: str
    case_id: str
    page: str
    passage: str
    claim: str
    label: str
    revision_type: str


def parse_row(partition: str, record: Mapping[str, Any]) -> Row:
    missing = [name for name in REQUIRED_FIELDS if record.get(name) in (None, "")]
    if missing:
        raise VerificationError(f"{partition} row is missing fields: {', '.join(missing)}")
    passage, claim = record["evidence"], record["claim"]
    if not isinstance(passage, str) or not isinstance(claim, str):
        raise VerificationError(f"{partition} row text fields must be strings")
    return Row(
        partition=partition,
        unique_id=str(record["unique_id"]),
        case_id=str(record["case_id"]),
        page=str(record["page"]),
        passage=passage,
        claim=claim,
        label=map_upstream_label(record["label"]),
        revision_type=str(record.get("revision_type", "unknown")),
    )


def read_partition(path: Path, partition: str) -> list[Row]:
    with path.open(encoding="utf-8") as handle:
        return [parse_row(partition, json.loads(line)) for line in handle if line.strip()]


def page_key(page: str) -> str:
    return normalize(page.replace("_", " "))


def _find(parents: list[int], index: int) -> int:
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def components(rows: Sequence[Row]) -> list[list[Row]]:
    """Union rows sharing a case, an article or an identical normalized pair."""
    parents = list(range(len(rows)))
    seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        keys = (
            ("case", row.case_id),
            ("page", page_key(row.page)),
            ("pair", normalize(row.passage) + "\x00" + normalize(row.claim)),
        )
        for key in keys:
            other = seen.setdefault(key, index)
            parents[_find(parents, index)] = _find(parents, other)
    grouped: dict[int, list[Row]] = {}
    for index, row in enumerate(rows):
        grouped.setdefault(_find(parents, index), []).append(row)
    return list(grouped.values())


def _deduplicate(rows: Sequence[Row], counts: Counter[str]) -> list[Row]:
    """Drop repeated pairs; drop every copy when the copies disagree."""
    by_pair: dict[str, list[Row]] = {}
    for row in rows:
        by_pair.setdefault(normalize(row.passage) + "\x00" + normalize(row.claim), []).append(row)
    kept = []
    for copies in by_pair.values():
        if len({copy.label for copy in copies}) > 1:
            counts["conflicting_duplicate_rows"] += len(copies)
            continue
        kept.append(copies[0])
        counts["duplicate_rows"] += len(copies) - 1
    return kept


def _take(
    groups: list[list[Row]], target: int, cap: int
) -> tuple[list[tuple[str, Row]], list[list[Row]]]:
    """Fill ``target`` rows with whole cases, returning the unused groups."""
    chosen: list[tuple[str, Row]] = []
    used = 0
    while used < len(groups) and len(chosen) < target:
        group = groups[used]
        used += 1
        cases: dict[str, list[Row]] = {}
        for row in group:
            cases.setdefault(row.case_id, []).append(row)
        identifier = min(row.unique_id for row in group)
        taken = 0
        for case in cases.values():
            if taken + len(case) > cap or len(chosen) + len(case) > target:
                continue
            chosen.extend((identifier, row) for row in case)
            taken += len(case)
    return chosen, groups[used:]


def build_splits(
    rows: Iterable[Row],
    targets: Mapping[str, int],
    seed: int,
    rows_per_group: int,
    excluded_pages: set[str],
    excluded_texts: set[str],
) -> tuple[dict[str, list[Pair]], dict[str, Any]]:
    """Return train/selection/calibration/test pairs and an attrition report."""
    counts: Counter[str] = Counter()
    eligible = []
    for row in rows:
        counts[f"input_{row.partition}"] += 1
        if page_key(row.page) in excluded_pages:
            counts["excluded_benchmark_article_rows"] += 1
        elif normalize(row.claim) in excluded_texts or normalize(row.passage) in excluded_texts:
            counts["excluded_fixture_or_benchmark_text_rows"] += 1
        else:
            eligible.append(row)

    pools: dict[str, list[list[Row]]] = {name: [] for name in PARTITIONS}
    for group in components(eligible):
        partitions = {row.partition for row in group}
        if len(partitions) > 1:
            counts["quarantined_cross_partition_groups"] += 1
            counts["quarantined_cross_partition_rows"] += len(group)
            continue
        kept = _deduplicate(sorted(group, key=lambda row: row.unique_id), counts)
        if kept:
            pools[partitions.pop()].append(kept)

    rng = random.Random(seed)
    for pool in pools.values():
        pool.sort(key=lambda group: min(row.unique_id for row in group))
        rng.shuffle(pool)

    chosen: dict[str, list[tuple[str, Row]]] = {}
    chosen["train"], _ = _take(pools["train"], targets["train"], rows_per_group)
    chosen["selection"], rest = _take(pools["dev"], targets["selection"], rows_per_group)
    chosen["calibration"], _ = _take(rest, targets["calibration"], rows_per_group)
    chosen["test"], _ = _take(pools["test"], targets["test"], rows_per_group)

    splits = {}
    report: dict[str, Any] = {"seed": seed, "rows_per_group_cap": rows_per_group, "splits": {}}
    for name, selected in chosen.items():
        pairs = [
            Pair(row.unique_id, row.passage, row.claim, row.label, group) for group, row in selected
        ]
        labels = Counter(pair.label for pair in pairs)
        if len(pairs) < targets[name] or any(not labels[label] for label in LABELS):
            raise VerificationError(
                f"split {name!r} is infeasible: {len(pairs)} of {targets[name]} pairs, "
                f"labels {dict(labels)}; stop and request approval"
            )
        splits[name] = pairs
        report["splits"][name] = {
            "pairs": len(pairs),
            "groups": len({pair.group for pair in pairs}),
            "labels": {label: labels[label] for label in LABELS},
            "revision_types": dict(Counter(row.revision_type for _, row in selected)),
            "split_ids_sha256": hashlib.sha256(
                "\n".join(sorted(pair.pair_id for pair in pairs)).encode()
            ).hexdigest(),
        }
    report["attrition"] = dict(counts)
    return splits, report


def write_pairs(path: Path, pairs: Sequence[Pair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair.__dict__, ensure_ascii=False, sort_keys=True) + "\n")


def read_pairs(path: Path) -> list[Pair]:
    with path.open(encoding="utf-8") as handle:
        return [Pair(**json.loads(line)) for line in handle if line.strip()]
