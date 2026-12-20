"""Retrieval evaluation: frozen questions, manual judgments and metrics.

Evaluation discipline for Phase 02 (corrections r01):

- Questions are frozen before evaluation: at least 10 answerable and at
  least 3 unanswerable questions per split.
- Families are the underlying entities or related article groups, never
  broad subjects or individual filenames. An explicit source-to-family
  mapping in the frozen judgment metadata must cover every corpus source,
  a family never spans both splits, and unanswerable controls may declare
  the family they reference, which must sit in that family's split.
- Passage judgments use grades 0/1/2 against a written rubric, made before
  looking at any ranking results. The judgment file records its own
  canonical SHA-256 and the corpus snapshot IDs.
- Development execution is separate from held-out scoring: the caller
  chooses which splits to score, and development never scores held-out
  questions. All frozen inputs are validated before any split runs. The
  held-out split is evaluated once, after development only; the lexical
  ranker has no tunable parameters, so no tuning was performed.
- Query-local retrieval and usage errors are recorded by question ID and
  the run continues with the remaining queries; failed counts and metric
  denominators are exposed, the incomplete report is written and the CLI
  exits nonzero. Manifest and index integrity failures stay fatal.
- Mean nDCG@10 uses gain 2^rel - 1 and discount log2(rank + 1), with
  unjudged passages counted as grade zero. Recall@10, per-query results
  (with the frozen question text, split and class), abstention rates by
  class and false answers are reported alongside.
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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.retrieval.answer import ask
from app.retrieval.corpus import canonical_json
from app.retrieval.errors import EvaluationError, RetrievalError, UsageError
from app.retrieval.ranking import RetrievalIndex, search

EVALUATION_VERSION = "retrieval-eval-2"
QUESTIONS_VERSION = "retrieval-questions-2"
JUDGMENTS_VERSION = "retrieval-judgments-2"
NDCG_CUTOFF = 10
TIMING_REPEATS = 5
TIMING_WARMUPS = 1
MIN_ANSWERABLE_PER_SPLIT = 10
MIN_UNANSWERABLE_PER_SPLIT = 3
SPLITS = ("development", "held_out")
QUERY_LOCAL_ERRORS = (RetrievalError, UsageError)

RUBRIC = (
    "Grade 2: the passage alone contains the specific fact the question asks "
    "for; a reader could answer correctly from it. Grade 1: the passage is on "
    "the same subject and gives partial or related context but not the "
    "specific fact. Grade 0: the passage does not help answer the question. "
    "Unjudged passages count as grade 0. Judgments were written from the "
    "corpus text before any ranking results were inspected. Families are the "
    "underlying entities, not subjects or filenames; a family never spans "
    "both splits."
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


def load_questions(path: Path) -> list[dict[str, Any]]:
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
    frozen: list[dict[str, Any]] = []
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
        if question["split"] not in SPLITS:
            raise EvaluationError(
                f"question {question['id']!r} has split {question['split']!r}; "
                f"expected one of {SPLITS}"
            )
        if question["class"] not in ("answerable", "unanswerable"):
            raise EvaluationError(
                f"question {question['id']!r} has class {question['class']!r}; "
                "expected 'answerable' or 'unanswerable'"
            )
        family = question.get("family")
        if family is not None and (not isinstance(family, str) or not family):
            raise EvaluationError(
                f"question {question['id']!r} has an invalid 'family'; "
                "omit it or use a non-empty string"
            )
        record: dict[str, Any] = {
            "id": question["id"],
            "text": question["text"],
            "split": question["split"],
            "class": question["class"],
        }
        if family is not None:
            record["family"] = family
        frozen.append(record)
    return frozen


def load_judgments(path: Path) -> dict[str, Any]:
    """Load and validate the frozen judgment file."""
    document = _load_json(path, "judgments")
    if document.get("judgments_version") != JUDGMENTS_VERSION:
        raise EvaluationError(
            f"judgments file {path} has unsupported judgments_version; "
            f"expected {JUDGMENTS_VERSION!r}"
        )
    for field in ("rubric", "judgment_sha256", "snapshot_ids", "source_families", "judgments"):
        if field not in document:
            raise EvaluationError(f"judgments file {path} is missing {field!r}")
    if not isinstance(document["rubric"], str) or not document["rubric"]:
        raise EvaluationError(f"judgments file {path} has an invalid rubric")
    if not isinstance(document["snapshot_ids"], dict):
        raise EvaluationError(f"judgments file {path} has invalid snapshot_ids")
    if not isinstance(document["source_families"], dict):
        raise EvaluationError(f"judgments file {path} has invalid source_families")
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


def validate_evaluation_inputs(
    index: RetrievalIndex,
    questions: list[dict[str, Any]],
    judgments: dict[str, Any],
) -> dict[str, dict[str, int]]:
    """Validate the full frozen inputs before any scoring happens.

    Returns the graded judgments keyed by question ID. Raises
    EvaluationError on any violation; callers treat these as fatal.
    """
    _check_split_minimums(questions)
    _check_family_coverage(index, judgments)
    graded = _check_judgments(index, questions, judgments)
    _check_family_splits(index, questions, judgments, graded)
    _check_control_families(index, questions, judgments, graded)
    _check_snapshot_ids(index, judgments)
    return graded


def _check_split_minimums(questions: list[dict[str, Any]]) -> None:
    for split in SPLITS:
        answerable = sum(1 for q in questions if q["split"] == split and q["class"] == "answerable")
        unanswerable = sum(
            1 for q in questions if q["split"] == split and q["class"] == "unanswerable"
        )
        if answerable < MIN_ANSWERABLE_PER_SPLIT:
            raise EvaluationError(
                f"split {split!r} has {answerable} answerable questions; "
                f"the frozen set requires at least {MIN_ANSWERABLE_PER_SPLIT}"
            )
        if unanswerable < MIN_UNANSWERABLE_PER_SPLIT:
            raise EvaluationError(
                f"split {split!r} has {unanswerable} unanswerable controls; "
                f"the frozen set requires at least {MIN_UNANSWERABLE_PER_SPLIT}"
            )


def _check_family_coverage(index: RetrievalIndex, judgments: dict[str, Any]) -> None:
    families = judgments["source_families"]
    mapped = set(families)
    corpus_sources = set(index.sources)
    missing = sorted(corpus_sources - mapped)
    extra = sorted(mapped - corpus_sources)
    if missing or extra:
        raise EvaluationError(
            "source_families must cover every corpus source exactly; "
            f"missing: {missing}, unknown: {extra}"
        )
    for source_id, family in families.items():
        if not isinstance(family, str) or not family:
            raise EvaluationError(f"source_families entry for {source_id!r} is invalid")


def _check_judgments(
    index: RetrievalIndex,
    questions: list[dict[str, Any]],
    judgments: dict[str, Any],
) -> dict[str, dict[str, int]]:
    question_by_id = {question["id"]: question for question in questions}
    graded: dict[str, dict[str, int]] = {}
    for question_id, grades in judgments["judgments"].items():
        if question_id not in question_by_id:
            raise EvaluationError(
                f"judgments reference unknown question {question_id!r}; "
                "the question set and judgments are out of sync"
            )
        if not isinstance(grades, dict) or not grades:
            raise EvaluationError(f"judgments for {question_id!r} must be a non-empty object")
        if question_by_id[question_id]["class"] == "unanswerable":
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
    return graded


def _family_splits(
    index: RetrievalIndex,
    questions: list[dict[str, Any]],
    judgments: dict[str, Any],
    graded: dict[str, dict[str, int]],
) -> dict[str, set[str]]:
    """Map each family to the splits whose questions judge its sources."""
    split_by_question = {question["id"]: question["split"] for question in questions}
    family_splits: dict[str, set[str]] = {}
    for question_id, grades in graded.items():
        split = split_by_question[question_id]
        for passage_id in grades:
            source_id = index.passages[passage_id]["source_id"]
            family = judgments["source_families"][source_id]
            family_splits.setdefault(family, set()).add(split)
    return family_splits


def _check_family_splits(
    index: RetrievalIndex,
    questions: list[dict[str, Any]],
    judgments: dict[str, Any],
    graded: dict[str, dict[str, int]],
) -> None:
    family_splits = _family_splits(index, questions, judgments, graded)
    for family, splits in sorted(family_splits.items()):
        if len(splits) > 1:
            raise EvaluationError(
                f"family {family!r} spans both splits {sorted(splits)}; "
                "families must stay within one split (distinct document IDs "
                "of the same entity do not separate families)"
            )


def _check_control_families(
    index: RetrievalIndex,
    questions: list[dict[str, Any]],
    judgments: dict[str, Any],
    graded: dict[str, dict[str, int]],
) -> None:
    known_families = set(judgments["source_families"].values())
    family_splits = _family_splits(index, questions, judgments, graded)
    for question in questions:
        family = question.get("family")
        if family is None:
            continue
        if family not in known_families:
            raise EvaluationError(
                f"control question {question['id']!r} references family {family!r} "
                "which no corpus source maps to"
            )
        judged_splits = family_splits.get(family, set())
        if judged_splits and question["split"] not in judged_splits:
            raise EvaluationError(
                f"control question {question['id']!r} references family {family!r} "
                f"judged in {sorted(judged_splits)}, but the control sits in split "
                f"{question['split']!r}; controls linked to an entity must sit in "
                "that entity's split"
            )


def _check_snapshot_ids(index: RetrievalIndex, judgments: dict[str, Any]) -> None:
    for source_id, snapshot_id in judgments["snapshot_ids"].items():
        source = index.sources.get(source_id)
        if source is None or source["snapshot_id"] != snapshot_id:
            raise EvaluationError(
                f"judgments were frozen against a different snapshot for {source_id!r}; "
                "re-freeze the judgments or rebuild the index from the pinned corpus"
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


def run_split(
    index: RetrievalIndex,
    questions: list[dict[str, Any]],
    graded: dict[str, dict[str, int]],
    split: str,
) -> dict[str, Any]:
    """Score one split. Query-local errors are recorded; the run continues."""
    per_query: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    all_samples: list[float] = []
    totals = {
        "answerable": 0,
        "unanswerable": 0,
        "answerable_evaluated": 0,
        "unanswerable_evaluated": 0,
        "answerable_abstained": 0,
        "unanswerable_abstained": 0,
        "false_answers_answerable": 0,
        "false_answers_unanswerable": 0,
    }
    ndcg_values: list[float] = []
    recall_values: list[float] = []

    for question in questions:
        if question["split"] != split:
            continue
        record: dict[str, Any] = {
            "question_id": question["id"],
            "question": question["text"],
            "split": question["split"],
            "class": question["class"],
        }
        totals[question["class"]] += 1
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
                ndcg_values.append(record["ndcg_at_10"])
                recall_values.append(record["recall_at_10"])
                totals["answerable_evaluated"] += 1
                if draft["status"] == "abstained":
                    totals["answerable_abstained"] += 1
                else:
                    top_id = draft["citations"][0]["passage_id"]
                    record["top_passage_id"] = top_id
                    record["top_passage_grade"] = grades.get(top_id, 0)
                    if grades.get(top_id, 0) < 1:
                        totals["false_answers_answerable"] += 1
                        record["false_answer"] = (
                            "answered with a passage judged grade 0 or unjudged"
                        )
            else:
                totals["unanswerable_evaluated"] += 1
                if draft["status"] == "abstained":
                    totals["unanswerable_abstained"] += 1
                else:
                    totals["false_answers_unanswerable"] += 1
                    record["top_passage_id"] = draft["citations"][0]["passage_id"]
                    record["false_answer"] = "answered an unanswerable control"
        except QUERY_LOCAL_ERRORS as error:
            # Query-local failure: record it by ID and keep scoring the rest.
            record["status"] = "failed"
            record["failure"] = str(error)
            failures.append({"question_id": question["id"], "error": str(error)})
        per_query.append(record)

    answerable_evaluated = totals["answerable_evaluated"]
    unanswerable_evaluated = totals["unanswerable_evaluated"]
    metrics: dict[str, Any] = {
        "answerable_questions": totals["answerable"],
        "unanswerable_controls": totals["unanswerable"],
        "answerable_evaluated": answerable_evaluated,
        "unanswerable_evaluated": unanswerable_evaluated,
        "failed_queries": len(failures),
        "mean_ndcg_at_10": (sum(ndcg_values) / len(ndcg_values) if ndcg_values else None),
        "mean_recall_at_10": (sum(recall_values) / len(recall_values) if recall_values else None),
        "abstention_rate_answerable": (
            totals["answerable_abstained"] / answerable_evaluated if answerable_evaluated else None
        ),
        "abstention_rate_unanswerable": (
            totals["unanswerable_abstained"] / unanswerable_evaluated
            if unanswerable_evaluated
            else None
        ),
        "false_answers_answerable": totals["false_answers_answerable"],
        "false_answers_unanswerable": totals["false_answers_unanswerable"],
    }
    return {
        "per_query": per_query,
        "metrics": metrics,
        "failures": failures,
        "samples": all_samples,
    }


def evaluate(
    index: RetrievalIndex,
    questions: list[dict[str, Any]],
    judgments: dict[str, Any],
    corpus_kind: str,
    build_time_ms: float,
    index_bytes: int,
    index_sha256: str,
    splits: Sequence[str] = SPLITS,
    data_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate all frozen inputs, then score the requested splits.

    Development and held-out scoring are separate: callers score
    development first and held-out exactly once, after development only.
    """
    chosen = list(dict.fromkeys(splits))
    for split in chosen:
        if split not in SPLITS:
            raise EvaluationError(f"unknown split {split!r}; expected one of {SPLITS}")
    graded = validate_evaluation_inputs(index, questions, judgments)

    results = {split: run_split(index, questions, graded, split) for split in chosen}
    per_query = [record for split in chosen for record in results[split]["per_query"]]
    failures = [failure for split in chosen for failure in results[split]["failures"]]
    all_samples = [sample for split in chosen for sample in results[split]["samples"]]

    families_sha256 = hashlib.sha256(
        canonical_json(judgments["source_families"]).encode("utf-8")
    ).hexdigest()
    questions_sha256 = hashlib.sha256(canonical_json(questions).encode("utf-8")).hexdigest()
    benchmark_version = judgments.get("benchmark_version")

    return {
        "evaluation_version": EVALUATION_VERSION,
        "status": "incomplete" if failures else "complete",
        "splits_scored": chosen,
        "inputs": {
            "benchmark_version": benchmark_version,
            "questions_sha256": questions_sha256,
            "judgment_sha256": judgments["judgment_sha256"],
            "families_sha256": families_sha256,
            "manifest_digest": index.manifest_digest,
        },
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
            "family_count": len(set(judgments["source_families"].values())),
        },
        "timing": {
            "repeats_per_query": TIMING_REPEATS,
            "warmups_per_query": TIMING_WARMUPS,
            "excluded": "index load and answer generation",
            "p50_ms": percentile(all_samples, 0.50) if all_samples else None,
            "p95_ms": percentile(all_samples, 0.95) if all_samples else None,
            "sample_count": len(all_samples),
        },
        "metrics": {split: results[split]["metrics"] for split in chosen},
        "per_query": per_query,
        "failures": failures,
        "data_provenance": data_provenance,
        "local_generator_comparison": {
            "status": "not_run",
            "reason": (
                "No approved local generator is available; an opt-in comparison "
                "requires separate model approval, no automatic installation, "
                "API keys or remote fallback"
            ),
        },
    }
