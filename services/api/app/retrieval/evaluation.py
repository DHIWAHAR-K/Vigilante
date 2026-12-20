"""Retrieval evaluation: frozen questions, manual judgments and metrics.

Evaluation discipline for Phase 02:

- Questions are frozen before evaluation: at least 20 answerable questions
  (10 development, 10 held-out) plus unanswerable controls split evenly.
- Source families are disjoint across splits: a source judged for one
  split is never judged for the other.
- Passage judgments use grades 0/1/2 against a written rubric, made before
  looking at any ranking results. The judgment file records its own
  canonical SHA-256 and the corpus snapshot IDs.
- The held-out split is evaluated once, after development only; the
  lexical ranker of this phase has no tunable parameters, so no tuning
  was performed.
- Mean nDCG@10 uses gain 2^rel - 1 and discount log2(rank + 1), with
  unjudged passages counted as grade zero. Recall@10, per-query results,
  abstention rates by class and false answers are reported alongside.
- Warm search latency is measured as p50/p95 over five timed repeats per
  query after one warmup, excluding index load and answer generation.
- No quality threshold is invented: raw numbers, misses and failures are
  reported as they are.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any

from app.retrieval.answer import ask
from app.retrieval.corpus import canonical_json
from app.retrieval.errors import EvaluationError
from app.retrieval.ranking import RetrievalIndex, search

EVALUATION_VERSION = "retrieval-eval-1"
QUESTIONS_VERSION = "retrieval-questions-1"
JUDGMENTS_VERSION = "retrieval-judgments-1"
NDCG_CUTOFF = 10
TIMING_REPEATS = 5
TIMING_WARMUPS = 1

RUBRIC = (
    "Grade 2: the passage alone contains the specific fact the question asks "
    "for; a reader could answer correctly from it. Grade 1: the passage is on "
    "the same subject and gives partial or related context but not the "
    "specific fact. Grade 0: the passage does not help answer the question. "
    "Unjudged passages count as grade 0. Judgments were written from the "
    "corpus text before any ranking results were inspected."
)


def _load_json(path: Path, kind: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise EvaluationError(f"cannot read {kind} file {path}: {error}") from None
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvaluationError(f"{kind} file {path} is corrupt: {error}") from None
    if not isinstance(document, dict):
        raise EvaluationError(f"{kind} file {path} must be a JSON object")
    return document


def load_questions(path: Path) -> list[dict[str, str]]:
    """Load and validate the frozen question set."""
    document = _load_json(path, "questions")
    if document.get("questions_version") != QUESTIONS_VERSION:
        raise EvaluationError(
            f"questions file {path} has unsupported questions_version; "
            f"expected {QUESTIONS_VERSION!r}"
        )
    questions = document.get("questions")
    if not isinstance(questions, list) or not questions:
        raise EvaluationError(f"questions file {path} must list at least one question")
    seen: set[str] = set()
    frozen: list[dict[str, str]] = []
    for position, question in enumerate(questions):
        if not isinstance(question, dict):
            raise EvaluationError(f"question #{position} must be an object")
        for field in ("id", "text", "split", "class"):
            value = question.get(field)
            if not isinstance(value, str) or not value:
                raise EvaluationError(f"question #{position} has an invalid {field!r}")
        if question["id"] in seen:
            raise EvaluationError(f"duplicate question id {question['id']!r}")
        seen.add(question["id"])
        if question["split"] not in ("development", "held_out"):
            raise EvaluationError(
                f"question {question['id']!r} has split {question['split']!r}; "
                "expected 'development' or 'held_out'"
            )
        if question["class"] not in ("answerable", "unanswerable"):
            raise EvaluationError(
                f"question {question['id']!r} has class {question['class']!r}; "
                "expected 'answerable' or 'unanswerable'"
            )
        frozen.append(
            {
                "id": question["id"],
                "text": question["text"],
                "split": question["split"],
                "class": question["class"],
            }
        )
    return frozen


def load_judgments(path: Path) -> dict[str, Any]:
    """Load and validate the frozen judgment file."""
    document = _load_json(path, "judgments")
    if document.get("judgments_version") != JUDGMENTS_VERSION:
        raise EvaluationError(
            f"judgments file {path} has unsupported judgments_version; "
            f"expected {JUDGMENTS_VERSION!r}"
        )
    for field in ("rubric", "judgment_sha256", "snapshot_ids", "judgments"):
        if field not in document:
            raise EvaluationError(f"judgments file {path} is missing {field!r}")
    if not isinstance(document["rubric"], str) or not document["rubric"]:
        raise EvaluationError(f"judgments file {path} has an invalid rubric")
    if not isinstance(document["snapshot_ids"], dict):
        raise EvaluationError(f"judgments file {path} has invalid snapshot_ids")
    if not isinstance(document["judgments"], dict):
        raise EvaluationError(f"judgments file {path} has invalid judgments")
    recorded = document["judgment_sha256"]
    payload = dict(document)
    payload.pop("judgment_sha256")
    computed = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    if recorded != computed:
        raise EvaluationError(
            f"judgments file {path} failed its integrity hash: recorded {recorded}, "
            f"computed {computed}; the file was modified after freezing"
        )
    return document


def _validate_inputs(
    index: RetrievalIndex,
    questions: list[dict[str, str]],
    judgments: dict[str, Any],
) -> dict[str, dict[str, int]]:
    """Cross-check judgments against the index and the question set."""
    question_ids = {question["id"] for question in questions}
    question_classes = {question["id"]: question["class"] for question in questions}
    graded: dict[str, dict[str, int]] = {}
    for question_id, grades in judgments["judgments"].items():
        if question_id not in question_ids:
            raise EvaluationError(
                f"judgments reference unknown question {question_id!r}; "
                "the question set and judgments are out of sync"
            )
        if not isinstance(grades, dict) or not grades:
            raise EvaluationError(f"judgments for {question_id!r} must be a non-empty object")
        if question_classes[question_id] == "unanswerable":
            raise EvaluationError(f"unanswerable question {question_id!r} must not carry judgments")
        checked: dict[str, int] = {}
        for passage_id, grade in grades.items():
            if passage_id not in index.passages:
                raise EvaluationError(
                    f"judgments for {question_id!r} reference dangling passage ID "
                    f"{passage_id!r}; it is not in the index"
                )
            if grade not in (0, 1, 2):
                raise EvaluationError(
                    f"judgments for {question_id!r} give passage {passage_id!r} "
                    f"grade {grade!r}; expected 0, 1 or 2"
                )
            checked[passage_id] = grade
        graded[question_id] = checked
    for question in questions:
        if question["class"] != "answerable":
            continue
        grades = graded.get(question["id"], {})
        if not any(grade >= 1 for grade in grades.values()):
            raise EvaluationError(
                f"answerable question {question['id']!r} has no positive judgment; "
                "judge it before evaluating"
            )
    _check_family_disjointness(index, questions, graded)
    return graded


def _check_family_disjointness(
    index: RetrievalIndex,
    questions: list[dict[str, str]],
    graded: dict[str, dict[str, int]],
) -> None:
    """A source family judged for one split must not appear in the other."""
    split_by_question = {question["id"]: question["split"] for question in questions}
    source_splits: dict[str, set[str]] = {}
    for question_id, grades in graded.items():
        split = split_by_question[question_id]
        for passage_id in grades:
            source_id = index.passages[passage_id]["source_id"]
            source_splits.setdefault(source_id, set()).add(split)
    for source_id, splits in sorted(source_splits.items()):
        if len(splits) > 1:
            raise EvaluationError(
                f"source family {source_id!r} is not disjoint across splits: "
                f"{sorted(splits)}; re-freeze the question set"
            )


def ndcg_at_10(ranked_ids: list[str], grades: dict[str, int]) -> float:
    """nDCG@10 with gain 2^rel - 1 and discount log2(rank + 1).

    Unjudged passages count as grade zero. When there is no positive grade
    the ideal DCG is zero and the score is defined as 0.0.
    """

    def dcg(id_sequence: list[str]) -> float:
        total = 0.0
        for rank, passage_id in enumerate(id_sequence[:NDCG_CUTOFF], start=1):
            gain = 2.0 ** grades.get(passage_id, 0) - 1.0
            total += gain / math.log2(rank + 1)
        return total

    ideal = dcg(sorted(grades, key=lambda pid: (-grades[pid], pid)))
    if ideal <= 0.0:
        return 0.0
    return dcg(ranked_ids) / ideal


def recall_at_10(ranked_ids: list[str], grades: dict[str, int]) -> float:
    """Fraction of positive (grade >= 1) passages retrieved in the top ten."""
    positives = {pid for pid, grade in grades.items() if grade >= 1}
    if not positives:
        return 0.0
    retrieved = set(ranked_ids[:NDCG_CUTOFF])
    return len(positives & retrieved) / len(positives)


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of a non-empty sample."""
    if not values:
        raise EvaluationError("percentile of an empty sample")
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def _time_search(index: RetrievalIndex, question: str) -> tuple[float, list[float]]:
    """Warm p50 per query plus all timed samples, excluding load and generation."""
    for _ in range(TIMING_WARMUPS):
        search(index, question)
    samples: list[float] = []
    for _ in range(TIMING_REPEATS):
        started = time.perf_counter()
        search(index, question)
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples), samples


def evaluate(
    index: RetrievalIndex,
    questions: list[dict[str, str]],
    judgments: dict[str, Any],
    corpus_kind: str,
    build_time_ms: float,
    index_bytes: int,
    index_sha256: str,
) -> dict[str, Any]:
    """Run the frozen evaluation and produce the report document."""
    graded = _validate_inputs(index, questions, judgments)

    per_query: list[dict[str, Any]] = []
    all_samples: list[float] = []
    failures: list[dict[str, str]] = []
    split_summary: dict[str, dict[str, Any]] = {}
    for split in ("development", "held_out"):
        split_summary[split] = {
            "answerable": 0,
            "unanswerable": 0,
            "ndcg_values": [],
            "recall_values": [],
            "answerable_abstained": 0,
            "unanswerable_abstained": 0,
            "false_answers_answerable": 0,
            "false_answers_unanswerable": 0,
        }

    for question in questions:
        record: dict[str, Any] = {
            "question_id": question["id"],
            "split": question["split"],
            "class": question["class"],
        }
        summary = split_summary[question["split"]]
        summary[question["class"]] += 1
        try:
            grades = graded.get(question["id"], {})
            draft = ask(index, question["text"])
            hits = search(index, question["text"])
            ranked_ids = [hit.passage_id for hit in hits]
            median_ms, samples = _time_search(index, question["text"])
            all_samples.extend(samples)
            record["status"] = draft["status"]
            record["median_search_ms"] = median_ms
            if question["class"] == "answerable":
                record["ndcg_at_10"] = ndcg_at_10(ranked_ids, grades)
                record["recall_at_10"] = recall_at_10(ranked_ids, grades)
                positives = {pid for pid, grade in grades.items() if grade >= 1}
                record["misses"] = sorted(positives - set(ranked_ids[:NDCG_CUTOFF]))
                summary["ndcg_values"].append(record["ndcg_at_10"])
                summary["recall_values"].append(record["recall_at_10"])
                if draft["status"] == "abstained":
                    summary["answerable_abstained"] += 1
                else:
                    top_id = draft["citations"][0]["passage_id"]
                    record["top_passage_id"] = top_id
                    record["top_passage_grade"] = grades.get(top_id, 0)
                    if grades.get(top_id, 0) < 1:
                        summary["false_answers_answerable"] += 1
                        record["false_answer"] = (
                            "answered with a passage judged grade 0 or unjudged"
                        )
            else:
                if draft["status"] == "abstained":
                    summary["unanswerable_abstained"] += 1
                else:
                    summary["false_answers_unanswerable"] += 1
                    record["top_passage_id"] = draft["citations"][0]["passage_id"]
                    record["false_answer"] = "answered an unanswerable control"
        except EvaluationError as error:
            record["status"] = "failed"
            record["failure"] = str(error)
            failures.append({"question_id": question["id"], "error": str(error)})
        per_query.append(record)

    metrics: dict[str, Any] = {}
    for split in ("development", "held_out"):
        summary = split_summary[split]
        answerable = summary["answerable"]
        unanswerable = summary["unanswerable"]
        metrics[split] = {
            "answerable_questions": answerable,
            "unanswerable_controls": unanswerable,
            "mean_ndcg_at_10": (
                sum(summary["ndcg_values"]) / len(summary["ndcg_values"])
                if summary["ndcg_values"]
                else None
            ),
            "mean_recall_at_10": (
                sum(summary["recall_values"]) / len(summary["recall_values"])
                if summary["recall_values"]
                else None
            ),
            "abstention_rate_answerable": (
                summary["answerable_abstained"] / answerable if answerable else None
            ),
            "abstention_rate_unanswerable": (
                summary["unanswerable_abstained"] / unanswerable if unanswerable else None
            ),
            "false_answers_answerable": summary["false_answers_answerable"],
            "false_answers_unanswerable": summary["false_answers_unanswerable"],
        }

    judgment_snapshot_ok = all(
        index.sources[source_id]["snapshot_id"] == snapshot_id
        for source_id, snapshot_id in judgments["snapshot_ids"].items()
    )
    if not judgment_snapshot_ok:
        raise EvaluationError(
            "judgments were frozen against different snapshot IDs than the index; "
            "re-freeze the judgments or rebuild the index from the pinned corpus"
        )

    return {
        "evaluation_version": EVALUATION_VERSION,
        "corpus": {
            "kind": corpus_kind,
            "index_sha256": index_sha256,
            "index_bytes": index_bytes,
            "build_time_ms": build_time_ms,
            "source_count": len(index.sources),
            "passage_count": index.n_passages,
        },
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
        },
        "judgments": {
            "judgment_sha256": judgments["judgment_sha256"],
            "rubric_sha256": hashlib.sha256(judgments["rubric"].encode("utf-8")).hexdigest(),
            "graded_questions": len(graded),
        },
        "timing": {
            "repeats_per_query": TIMING_REPEATS,
            "warmups_per_query": TIMING_WARMUPS,
            "excluded": "index load and answer generation",
            "p50_ms": percentile(all_samples, 0.50) if all_samples else None,
            "p95_ms": percentile(all_samples, 0.95) if all_samples else None,
            "sample_count": len(all_samples),
        },
        "metrics": metrics,
        "per_query": per_query,
        "failures": failures,
        "local_generator_comparison": {
            "status": "not_run",
            "reason": (
                "No approved local generator is available; an opt-in comparison "
                "requires separate model approval, no automatic installation, "
                "API keys or remote fallback"
            ),
        },
        "real_data_gate": {
            "status": "blocked",
            "reason": (
                "Network acquisition of the Wikipedia sample requires explicit "
                "opt-in; synthetic results are reported separately and no fixture "
                "scores were substituted"
            ),
        },
    }
