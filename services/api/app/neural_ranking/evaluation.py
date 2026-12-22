"""Comparative evaluation of lexical, dense, fused and reranked orderings.

Only the requested split's questions are ever encoded or scored. Candidates
are frozen before any reranker runs, and every reranking arm must order
exactly that set. Unjudged passages count as grade zero; judged coverage is
reported separately. Unanswerable controls stay out of ranking means.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.backends import Encoder, PairScorer
from app.neural_ranking.dense import DenseIndex, rank_scores
from app.neural_ranking.fusion import (
    freeze_candidates,
    reciprocal_rank_fusion,
    require_same_candidates,
    verify_candidates,
)
from app.retrieval.errors import RetrievalError, UsageError
from app.retrieval.evaluation import ndcg_at_10, percentile
from app.retrieval.ranking import RetrievalIndex, search

RETRIEVERS = ("lexical", "dense", "fused")
COMPARISONS = (("stock", "fused"), ("tuned", "stock"), ("tuned", "fused"))
TIE_EPSILON = 1e-12


@dataclass(frozen=True)
class Runtime:
    index: RetrievalIndex
    dense: DenseIndex
    encoder: Encoder
    scorers: Mapping[str, PairScorer]
    settings: dict[str, Any]


def recall_at(ranked: Sequence[str], grades: Mapping[str, int], cutoff: int) -> float:
    positives = {pid for pid, grade in grades.items() if grade >= 1}
    if not positives:
        return 0.0
    return len(positives & set(ranked[:cutoff])) / len(positives)


def retrieve(runtime: Runtime, text: str) -> dict[str, list[tuple[str, float]]]:
    """BM25 (positive hits only) and dense rankings, then their fusion."""
    fusion = runtime.settings["fusion"]
    depth = fusion["depth_per_method"]
    lexical = [(hit.passage_id, hit.score) for hit in search(runtime.index, text, depth)]
    (vector,), _ = runtime.encoder.encode([text])
    scores = runtime.encoder.similarities(vector, runtime.dense.vectors)
    dense = rank_scores(runtime.dense.ids, scores, depth)
    fused = reciprocal_rank_fusion(
        [[pid for pid, _ in lexical], [pid for pid, _ in dense]], fusion["rrf_constant"]
    )
    return {"lexical": lexical, "dense": dense, "fused": fused}


def rerank(
    index: RetrievalIndex, scorer: PairScorer, query: str, candidates: Sequence[str]
) -> list[str]:
    """Order frozen candidates by score; ties keep the fused rank."""
    scores = scorer.score(query, [index.passages[pid]["text"] for pid in candidates])
    if len(scores) != len(candidates):
        raise RankingError("scorer returned the wrong number of scores")
    order = rank_scores([str(i).zfill(6) for i in range(len(candidates))], scores, len(candidates))
    ranked = [candidates[int(position)] for position, _ in order]
    require_same_candidates(candidates, ranked)
    return ranked


def _arm_metrics(ranked: Sequence[str], grades: Mapping[str, int]) -> dict[str, Any]:
    top = list(ranked[:10])
    return {
        "ndcg_at_10": ndcg_at_10(list(ranked), dict(grades)),
        "recall_at_10": recall_at(ranked, grades, 10),
        "top_passage_id": top[0] if top else None,
        "top_grade": grades.get(top[0], 0) if top else 0,
        "top_judged": bool(top) and top[0] in grades,
        "judged_coverage_at_10": sum(pid in grades for pid in top) / len(top) if top else 0.0,
    }


def _failure_types(
    ranked: Sequence[str], candidates: Sequence[str], grades: Mapping[str, int]
) -> list[str]:
    positives = {pid for pid, grade in grades.items() if grade >= 1}
    kinds: list[str] = []
    if positives - set(candidates):
        kinds.append("missing_candidates")
    reachable = positives & set(candidates)
    if reachable and ranked and grades.get(ranked[0], 0) < 1:
        kinds.append("poor_ordering")
    if ranked and ranked[0] not in grades:
        kinds.append("unjudged_top")
    return kinds


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_split(
    runtime: Runtime,
    questions: Sequence[dict[str, Any]],
    graded: Mapping[str, Mapping[str, int]],
    split: str,
) -> dict[str, Any]:
    chosen = [q for q in questions if q["split"] == split]
    records: dict[str, dict[str, Any]] = {}
    fused: dict[str, list[tuple[str, float]]] = {}
    rankings: dict[str, dict[str, list[str]]] = {}
    failures: list[dict[str, str]] = []
    for question in chosen:
        qid = question["id"]
        records[qid] = {"question_id": qid, "class": question["class"], "split": split}
        try:
            results = retrieve(runtime, question["text"])
        except (RetrievalError, UsageError) as error:
            failures.append({"question_id": qid, "stage": "retrieval", "error": str(error)})
            continue
        fused[qid] = results["fused"]
        rankings[qid] = {name: [pid for pid, _ in results[name]] for name in RETRIEVERS}
    frozen = freeze_candidates(fused, runtime.settings["fusion"]["candidates"])
    verify_candidates(frozen)
    candidates = {
        entry["question_id"]: [c["passage_id"] for c in entry["candidates"]]
        for entry in frozen["queries"]
    }
    arms = ["fused", *runtime.scorers]
    for question in chosen:
        qid = question["id"]
        if qid not in candidates:
            continue
        ordered = {"fused": candidates[qid]}
        for name, scorer in runtime.scorers.items():
            try:
                ordered[name] = rerank(runtime.index, scorer, question["text"], candidates[qid])
            except (RetrievalError, UsageError) as error:
                failures.append({"question_id": qid, "stage": name, "error": str(error)})
        record = records[qid]
        if question["class"] != "answerable":
            record["top_by_arm"] = {name: r[0] if r else None for name, r in ordered.items()}
            continue
        grades = graded.get(qid, {})
        positives = {pid for pid, grade in grades.items() if grade >= 1}
        record["retrieval"] = {
            name: {
                "recall_at_10": recall_at(ids, grades, 10),
                "recall_at_50": recall_at(ids, grades, 50),
                "ndcg_at_10": ndcg_at_10(ids, dict(grades)),
            }
            for name, ids in rankings[qid].items()
        }
        ideal = sorted(candidates[qid], key=lambda pid: (-grades.get(pid, 0), pid))
        record["oracle_ndcg_at_10"] = ndcg_at_10(ideal, dict(grades))
        record["candidate_recall"] = recall_at(candidates[qid], grades, len(candidates[qid]))
        record["all_positives_missing"] = not positives & set(candidates[qid])
        record["arms"] = {name: _arm_metrics(r, grades) for name, r in ordered.items()}
        record["failure_types"] = {
            name: _failure_types(r, candidates[qid], grades) for name, r in ordered.items()
        }
    per_query = [records[q["id"]] for q in chosen]
    return {
        "per_query": per_query,
        "candidates": frozen,
        "failures": failures,
        "summary": summarize(per_query, arms),
    }


def summarize(per_query: Sequence[dict[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
    answerable = [r for r in per_query if "arms" in r]
    summary: dict[str, Any] = {
        "answerable_evaluated": len(answerable),
        "controls_evaluated": sum("top_by_arm" in r for r in per_query),
        "queries_missing_all_positives": sum(r["all_positives_missing"] for r in answerable),
        "oracle_ndcg_at_10": _mean([r["oracle_ndcg_at_10"] for r in answerable]),
        "candidate_recall": _mean([r["candidate_recall"] for r in answerable]),
        "retrieval": {
            name: {
                metric: _mean([r["retrieval"][name][metric] for r in answerable])
                for metric in ("recall_at_10", "recall_at_50", "ndcg_at_10")
            }
            for name in RETRIEVERS
        },
        "arms": {},
        "paired": {},
    }
    for arm in arms:
        rows = [r for r in answerable if arm in r["arms"]]
        summary["arms"][arm] = {
            "queries": len(rows),
            "ndcg_at_10": _mean([r["arms"][arm]["ndcg_at_10"] for r in rows]),
            "recall_at_10": _mean([r["arms"][arm]["recall_at_10"] for r in rows]),
            "grade2_top_hit_rate": _mean([float(r["arms"][arm]["top_grade"] == 2) for r in rows]),
            "judged_coverage_at_10": _mean([r["arms"][arm]["judged_coverage_at_10"] for r in rows]),
            "failure_counts": {
                kind: sum(kind in r["failure_types"][arm] for r in rows)
                for kind in ("missing_candidates", "poor_ordering", "unjudged_top")
            },
        }
    for new, base in COMPARISONS:
        rows = [r for r in answerable if new in r["arms"] and base in r["arms"]]
        if not rows:
            continue
        deltas = {
            r["question_id"]: r["arms"][new]["ndcg_at_10"] - r["arms"][base]["ndcg_at_10"]
            for r in rows
        }
        summary["paired"][f"{new}_minus_{base}"] = {
            "queries": len(rows),
            "mean_ndcg_delta": _mean(list(deltas.values())),
            "wins": sum(d > TIE_EPSILON for d in deltas.values()),
            "ties": sum(abs(d) <= TIE_EPSILON for d in deltas.values()),
            "losses": sum(d < -TIE_EPSILON for d in deltas.values()),
            "per_query_ndcg_delta": deltas,
        }
    return summary


def measure_latency(runtime: Runtime, questions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Warm, synchronized p50/p95 per stage over development queries only."""
    latency = runtime.settings["latency"]
    fusion = runtime.settings["fusion"]
    samples: dict[str, list[float]] = {}

    def timed(name: str, operation: Callable[[], Any], keep: bool) -> tuple[Any, float]:
        runtime.encoder.synchronize()
        started = time.perf_counter()
        value = operation()
        runtime.encoder.synchronize()
        for scorer in runtime.scorers.values():
            scorer.synchronize()
        elapsed = (time.perf_counter() - started) * 1000.0
        if keep:
            samples.setdefault(name, []).append(elapsed)
        return value, elapsed

    for question in (q for q in questions if q["split"] == "development"):
        text = question["text"]
        for repeat in range(latency["warmups"] + latency["repeats"]):
            keep = repeat >= latency["warmups"]
            hits, lexical_ms = timed(
                "lexical_search",
                partial(search, runtime.index, text, fusion["depth_per_method"]),
                keep,
            )
            encoded, encode_ms = timed(
                "query_encoding", partial(runtime.encoder.encode, [text]), keep
            )

            def dense_and_fuse(vector: Any = encoded[0][0], found: Any = hits) -> list[str]:
                scores = runtime.encoder.similarities(vector, runtime.dense.vectors)
                dense = rank_scores(runtime.dense.ids, scores, fusion["depth_per_method"])
                fused = reciprocal_rank_fusion(
                    [[h.passage_id for h in found], [pid for pid, _ in dense]],
                    fusion["rrf_constant"],
                )
                return [pid for pid, _ in fused[: fusion["candidates"]]]

            candidates, search_ms = timed("dense_search_and_fusion", dense_and_fuse, keep)
            hybrid = lexical_ms + encode_ms + search_ms
            if keep:
                samples.setdefault("total_hybrid", []).append(hybrid)
            for name, scorer in runtime.scorers.items():
                _, rerank_ms = timed(
                    f"rerank_{name}",
                    partial(rerank, runtime.index, scorer, text, candidates),
                    keep,
                )
                if keep:
                    samples.setdefault(f"total_{name}", []).append(hybrid + rerank_ms)
    return {
        name: {
            "p50_ms": percentile(values, 0.5),
            "p95_ms": percentile(values, 0.95),
            "samples": len(values),
        }
        for name, values in samples.items()
    }
