"""Deterministic bounded training pilot from approved MS MARCO triples.

One triple is kept per normalized query. Queries are chosen by a seeded hash
(bottom-k), so the sample does not depend on row order or process state, and
the training and validation query groups are disjoint by construction. Only
evaluation question text and canonical corpus passage text are used for
exclusion; no judgments or labels are read.
"""

from __future__ import annotations

import gzip
import hashlib
import heapq
import json
import tarfile
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.settings import digest, file_sha256, write_json


def normalize(text: str) -> str:
    """NFKC, casefold and collapse whitespace; used only for matching."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _key(seed: int, *parts: str) -> int:
    payload = "\x1f".join([str(seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def read_tsv_lines(path: Path, allow_truncated: bool = False) -> Iterator[str]:
    """Stream lines from a ``.tsv``, ``.tsv.gz`` or ``.tar.gz`` file.

    ``allow_truncated`` accepts an approved byte-range prefix of an archive and
    drops the final partial line.
    """
    name = path.name
    try:
        if name.endswith((".tar.gz", ".tar.gz.part")):
            with tarfile.open(path, mode="r|gz") as archive:
                for member in archive:
                    handle = archive.extractfile(member)
                    if handle is not None:
                        yield from _complete_lines(handle, allow_truncated)
        elif name.endswith(".gz"):
            with gzip.open(path, "rb") as compressed:
                yield from _complete_lines(compressed, allow_truncated)
        else:
            with path.open("rb") as plain:
                yield from _complete_lines(plain, allow_truncated)
    except (EOFError, tarfile.ReadError) as error:
        if not allow_truncated:
            raise RankingError(f"truncated or corrupt archive {path.name}: {error}") from None


def _complete_lines(handle: Any, allow_truncated: bool) -> Iterator[str]:
    pending = b""
    while True:
        try:
            block = handle.read(65536)
        except (EOFError, tarfile.ReadError):
            if allow_truncated:
                return
            raise
        if not block:
            break
        *lines, pending = (pending + block).split(b"\n")
        for line in lines:
            yield line.decode("utf-8", errors="replace").rstrip("\r")
    if pending and not allow_truncated:
        yield pending.decode("utf-8", errors="replace").rstrip("\r")


def sample_pilot(
    lines: Iterable[str],
    seed: int,
    train_size: int,
    validation_size: int,
    excluded_queries: set[str],
    excluded_passages: set[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, int]]:
    """Select the pilot; exclusion sets must already be normalized."""
    wanted = train_size + validation_size
    heap: list[tuple[int, str]] = []  # max-heap over query keys, via negation
    chosen: dict[str, tuple[int, dict[str, str]]] = {}
    counts = {
        "rows_read": 0,
        "malformed_rows": 0,
        "excluded_query_rows": 0,
        "excluded_passage_rows_among_candidates": 0,
        "identical_pair_rows_among_candidates": 0,
    }
    for line in lines:
        counts["rows_read"] += 1
        fields = line.split("\t")
        if len(fields) != 3 or not all(field.strip() for field in fields):
            counts["malformed_rows"] += 1
            continue
        query, positive, negative = fields
        group = normalize(query)
        if group in excluded_queries:
            counts["excluded_query_rows"] += 1
            continue
        query_key = _key(seed, "query", group)
        if group not in chosen and len(chosen) >= wanted and query_key >= -heap[0][0]:
            continue
        first, second = normalize(positive), normalize(negative)
        if first in excluded_passages or second in excluded_passages:
            counts["excluded_passage_rows_among_candidates"] += 1
            continue
        if first == second:
            counts["identical_pair_rows_among_candidates"] += 1
            continue
        row_key = _key(seed, "row", query, positive, negative)
        row = {"query": query, "positive": positive, "negative": negative, "group": group}
        if group in chosen:
            if row_key < chosen[group][0]:
                chosen[group] = (row_key, row)
            continue
        chosen[group] = (row_key, row)
        heapq.heappush(heap, (-query_key, group))
        if len(chosen) > wanted:
            _, evicted = heapq.heappop(heap)
            del chosen[evicted]
    if len(chosen) < wanted:
        raise RankingError(f"only {len(chosen)} eligible query groups; {wanted} are required")
    ordered = sorted(chosen, key=lambda item: _key(seed, "partition", item))
    rows = [chosen[group][1] for group in ordered]
    return rows[validation_size:], rows[:validation_size], counts


def write_pilot(
    source: Path,
    output: Path,
    settings: dict[str, Any],
    excluded_queries: set[str],
    excluded_passages: set[str],
    provenance: dict[str, Any],
    allow_truncated: bool = False,
) -> dict[str, Any]:
    train, validation, counts = sample_pilot(
        read_tsv_lines(source, allow_truncated),
        settings["seed"],
        settings["pilot"]["train_triples"],
        settings["pilot"]["validation_triples"],
        excluded_queries,
        excluded_passages,
    )
    output.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, rows in (("train", train), ("validation", validation)):
        path = output / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        hashes[f"{name}_sha256"] = file_sha256(path)
    record = {
        "seed": settings["seed"],
        "train_triples": len(train),
        "validation_triples": len(validation),
        "shared_query_groups": len({r["group"] for r in train} & {r["group"] for r in validation}),
        "exclusions": counts,
        "source_sha256": file_sha256(source),
        "settings_sha256": digest(settings),
        "provenance": provenance,
        **hashes,
    }
    write_json(output / "pilot.json", record)
    return record


def read_triples(directory: Path, name: str) -> list[dict[str, str]]:
    record = json.loads((directory / "pilot.json").read_text(encoding="utf-8"))
    path = directory / f"{name}.jsonl"
    if file_sha256(path) != record[f"{name}_sha256"]:
        raise RankingError(f"{name} triples changed after freezing")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
