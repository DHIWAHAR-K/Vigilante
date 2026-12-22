"""Exact cosine dense retrieval over a cache bound to its inputs."""

from __future__ import annotations

import hashlib
import math
import sys
import time
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.backends import Encoder, Vector
from app.neural_ranking.settings import read_json, write_json
from app.retrieval.ranking import RetrievalIndex

CACHE_VERSION = "dense-cache-1"


@dataclass(frozen=True)
class DenseIndex:
    ids: list[str]
    vectors: list[Vector]
    header: dict[str, Any]


def validate_vectors(vectors: Sequence[Vector], count: int, dimension: int) -> None:
    if len(vectors) != count:
        raise RankingError(f"expected {count} vectors, got {len(vectors)}")
    for vector in vectors:
        if len(vector) != dimension:
            raise RankingError(f"vector dimension {len(vector)} does not match {dimension}")
        if not all(math.isfinite(value) for value in vector):
            raise RankingError("encoder produced a nonfinite value")


def _binding(index: RetrievalIndex, encoder: Encoder) -> dict[str, Any]:
    return {
        "cache_version": CACHE_VERSION,
        "manifest_digest": index.manifest_digest,
        "dimension": encoder.dimension,
        "ids": index.passage_ids_sorted,
        **encoder.identity(),
    }


def build_dense(index: RetrievalIndex, encoder: Encoder, path: Path) -> DenseIndex:
    """Encode every canonical passage once and persist the bound cache."""
    ids = index.passage_ids_sorted
    started = time.perf_counter()
    vectors, truncated = encoder.encode([index.passages[pid]["text"] for pid in ids])
    encoder.synchronize()
    elapsed = time.perf_counter() - started
    validate_vectors(vectors, len(ids), encoder.dimension)
    flat = array("f", (value for vector in vectors for value in vector))
    if sys.byteorder != "little":
        flat.byteswap()
    blob = flat.tobytes()
    header = {
        **_binding(index, encoder),
        "truncated_passages": truncated,
        "build_seconds": elapsed,
        "vectors_sha256": hashlib.sha256(blob).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".bin").write_bytes(blob)
    write_json(path.with_suffix(".json"), header)
    return load_dense(index, encoder, path)


def load_dense(index: RetrievalIndex, encoder: Encoder, path: Path) -> DenseIndex:
    """Load the cache, rejecting anything stale, corrupt or mismatched."""
    header = read_json(path.with_suffix(".json"))
    for key, expected in _binding(index, encoder).items():
        if header.get(key) != expected:
            raise RankingError(f"stale dense cache: {key!r} differs; rebuild with ranking-index")
    try:
        blob = path.with_suffix(".bin").read_bytes()
    except OSError as error:
        raise RankingError(f"cannot read dense vectors: {error}") from None
    if hashlib.sha256(blob).hexdigest() != header.get("vectors_sha256"):
        raise RankingError("dense vectors failed their digest; rebuild with ranking-index")
    flat = array("f")
    flat.frombytes(blob)
    if sys.byteorder != "little":
        flat.byteswap()
    size = encoder.dimension
    vectors = [list(flat[i : i + size]) for i in range(0, len(flat), size)]
    validate_vectors(vectors, len(header["ids"]), size)
    return DenseIndex(ids=header["ids"], vectors=vectors, header=header)


def rank_scores(ids: Sequence[str], scores: Sequence[float], depth: int) -> list[tuple[str, float]]:
    """Sort by score descending then ascending passage ID, keeping ``depth``."""
    if not all(math.isfinite(score) for score in scores):
        raise RankingError("nonfinite similarity score")
    pairs = sorted(zip(ids, scores, strict=True), key=lambda item: (-item[1], item[0]))
    return pairs[:depth]
