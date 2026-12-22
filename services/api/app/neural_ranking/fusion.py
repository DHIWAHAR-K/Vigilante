"""Reciprocal rank fusion and frozen candidate sets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.settings import digest


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], constant: int
) -> list[tuple[str, float]]:
    """Fuse one-based rankings; an absent passage contributes zero."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise RankingError("a ranking contains duplicate passage IDs")
        for rank, passage_id in enumerate(ranking, start=1):
            scores[passage_id] = scores.get(passage_id, 0.0) + 1.0 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def freeze_candidates(fused: dict[str, list[tuple[str, float]]], limit: int) -> dict[str, Any]:
    """Freeze the top fused candidates per query with a canonical digest."""
    queries = [
        {
            "question_id": question_id,
            "candidates": [
                {"passage_id": pid, "rank": rank, "score": score}
                for rank, (pid, score) in enumerate(fused[question_id][:limit], start=1)
            ],
        }
        for question_id in sorted(fused)
    ]
    return {"queries": queries, "digest": digest(queries)}


def verify_candidates(frozen: dict[str, Any]) -> None:
    if digest(frozen["queries"]) != frozen["digest"]:
        raise RankingError("candidate set changed after freezing")


def require_same_candidates(expected: Sequence[str], ranked: Sequence[str]) -> None:
    """A reranking arm must be a permutation of the frozen candidates."""
    if len(set(ranked)) != len(ranked):
        raise RankingError("reranked output contains duplicate candidates")
    if len(ranked) != len(expected) or set(ranked) != set(expected):
        raise RankingError("reranked output omits or adds candidates")
