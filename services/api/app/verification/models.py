"""Scoring interfaces that need no optional dependencies.

``LexicalControl`` is the comparison floor. ``FakeModel`` exists for tests only
and must be constructed explicitly; nothing ever falls back to it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Protocol

from app.verification.pairs import Pair, normalize
from app.verification.policy import Scored

_WORD = re.compile(r"\w+")
_NEGATIONS = frozenset({"no", "not", "never", "none", "without"})


class NliModel(Protocol):
    version: str

    def score(self, pairs: Sequence[Pair]) -> list[Scored]: ...


class LexicalControl:
    """Token overlap plus a negation mismatch; deliberately naive."""

    version = "lexical-overlap-1"

    def score(self, pairs: Sequence[Pair]) -> list[Scored]:
        results = []
        for pair in pairs:
            passage = set(_WORD.findall(normalize(pair.passage)))
            claim = set(_WORD.findall(normalize(pair.claim)))
            overlap = len(passage & claim) / len(claim) if claim else 0.0
            mismatch = bool(claim & _NEGATIONS) != bool(passage & _NEGATIONS)
            conflict = overlap if mismatch else 0.0
            support = 0.0 if mismatch else overlap
            results.append(Scored((8 * support, 8 * conflict, 8 * (1 - overlap))))
        return results


class FakeModel:
    """Test-only model with declared logits keyed by claim text."""

    def __init__(self, outputs: Mapping[str, Scored], version: str = "fake-test-only") -> None:
        self.version = version
        self._outputs = dict(outputs)

    def score(self, pairs: Sequence[Pair]) -> list[Scored]:
        return [self._outputs.get(pair.claim, Scored(None, "no_model_output")) for pair in pairs]
