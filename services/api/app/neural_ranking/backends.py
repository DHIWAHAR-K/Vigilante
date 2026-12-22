"""Encoder and pair-scorer interfaces with deterministic model-free fakes."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any, Protocol

from app.retrieval.ranking import tokenize

Vector = list[float]


class Encoder(Protocol):
    """A frozen text encoder producing L2-normalized vectors."""

    dimension: int

    def identity(self) -> dict[str, Any]: ...

    def encode(self, texts: Sequence[str]) -> tuple[list[Vector], int]:
        """Return vectors and the number of truncated inputs."""
        ...

    def similarities(self, query: Vector, matrix: Sequence[Vector]) -> list[float]: ...

    def synchronize(self) -> None: ...


class PairScorer(Protocol):
    """A query-passage relevance scorer; higher is better."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...

    def synchronize(self) -> None: ...


def dot(left: Vector, right: Vector) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


class FakeEncoder:
    """Hashed bag-of-words vectors. Contract tests only; not a semantic model."""

    dimension = 32

    def identity(self) -> dict[str, Any]:
        return {
            "model_revision": "fake-encoder-1",
            "tokenizer_revision": "unicode-wordrun-casefold-1",
            "pooling": "fake",
            "max_length": 0,
            "dtype": "float32",
        }

    def encode(self, texts: Sequence[str]) -> tuple[list[Vector], int]:
        vectors: list[Vector] = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in tokenize(text):
                bucket = hashlib.sha256(token.encode("utf-8")).digest()[0] % self.dimension
                vector[bucket] += 1.0
            norm = math.sqrt(math.fsum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors, 0

    def similarities(self, query: Vector, matrix: Sequence[Vector]) -> list[float]:
        return [dot(query, row) for row in matrix]

    def synchronize(self) -> None:
        return None


class FakeScorer:
    """Deterministic term-overlap scorer. Contract tests only."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        terms = set(tokenize(query))
        return [float(len(terms & set(tokenize(text)))) for text in passages]

    def synchronize(self) -> None:
        return None
