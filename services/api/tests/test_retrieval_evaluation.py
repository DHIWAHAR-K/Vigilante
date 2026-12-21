"""Evaluation metrics, judgment integrity, family and split discipline tests."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.retrieval.answer import ask
from app.retrieval.corpus import canonical_json, load_corpus
from app.retrieval.errors import RetrievalError
from app.retrieval.evaluation import (
    EvaluationError,
    evaluate,
    load_judgments,
    load_questions,
    ndcg_at_10,
    recall_at_10,
    validate_evaluation_inputs,
)
from app.retrieval.ranking import build_index

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "retrieval"


def test_hand_scored_ndcg() -> None:
    grades = {"p1": 2, "p2": 1, "p3": 0}
    # Ranked order p2, p3, p1:
    #   dcg = (2^1-1)/log2(2) + (2^0-1)/log2(3) + (2^2-1)/log2(4) = 1 + 0 + 1.5
    # Ideal order p1, p2, p3:
    #   idcg = (2^2-1)/log2(2) + (2^1-1)/log2(3) + (2^0-1)/log2(4)
    dcg = (2**1 - 1) / math.log2(2) + (2**0 - 1) / math.log2(3) + (2**2 - 1) / math.log2(4)
    idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3) + (2**0 - 1) / math.log2(4)
    assert dcg == pytest.approx(2.5)
    assert ndcg_at_10(["p2", "p3", "p1"], grades) == pytest.approx(dcg / idcg)


def test_ndcg_unjudged_counts_as_zero() -> None:
    grades = {"p1": 2}
    # p9 is unjudged and must contribute nothing.
    assert ndcg_at_10(["p9", "p1"], grades) == pytest.approx((2**2 - 1) / math.log2(3) / 3.0)


def test_ndcg_perfect_ranking() -> None:
    grades = {"p1": 2, "p2": 1}
    assert ndcg_at_10(["p1", "p2"], grades) == pytest.approx(1.0)


def test_recall_at_10() -> None:
    grades = {"p1": 2, "p2": 1, "p3": 0}
    assert recall_at_10(["p1", "p9"], grades) == pytest.approx(0.5)
    assert recall_at_10(["p1", "p2"], grades) == pytest.approx(1.0)
    assert recall_at_10(["p9"], grades) == pytest.approx(0.0)


def _committed_inputs() -> tuple:
    manifest_path = FIXTURES / "corpus" / "manifest.json"
    sources, digest = load_corpus(manifest_path)
    index = build_index(sources, digest)
    questions = load_questions(FIXTURES / "questions.json")
    judgments = load_judgments(FIXTURES / "judgments.json")
    return index, questions, judgments


def test_committed_benchmark_meets_split_minimums() -> None:
    questions = load_questions(FIXTURES / "questions.json")
    for split in ("development", "held_out"):
        answerable = [q for q in questions if q["split"] == split and q["class"] == "answerable"]
        controls = [q for q in questions if q["split"] == split and q["class"] == "unanswerable"]
        assert len(answerable) >= 10
        assert len(controls) >= 3
    # Held-out entities are absent from development judgments: family discipline.
    index, questions, judgments = _committed_inputs()
    graded = validate_evaluation_inputs(index, questions, judgments)
    families_by_split: dict[str, set[str]] = {"development": set(), "held_out": set()}
    for question_id, grades in graded.items():
        split = next(q["split"] for q in questions if q["id"] == question_id)
        for passage_id in grades:
            source_id = index.passages[passage_id]["source_id"]
            families_by_split[split].add(judgments["source_families"][source_id])
    assert families_by_split["development"].isdisjoint(families_by_split["held_out"])


def test_committed_judgments_verify_and_evaluate() -> None:
    index, questions, judgments = _committed_inputs()
    report = evaluate(
        index=index,
        questions=questions,
        judgments=judgments,
        corpus_kind="synthetic",
        build_time_ms=1.0,
        index_bytes=1000,
        index_sha256="0" * 64,
    )
    assert report["status"] == "complete"
    assert report["failures"] == []
    assert report["metrics"]["development"]["answerable_questions"] == 20
    assert report["metrics"]["development"]["unanswerable_controls"] == 5
    assert report["metrics"]["held_out"]["answerable_questions"] == 10
    assert report["metrics"]["held_out"]["unanswerable_controls"] == 3
    for split in ("development", "held_out"):
        metrics = report["metrics"][split]
        assert metrics["mean_ndcg_at_10"] is not None
        assert metrics["failed_queries"] == 0
    # Timing: five repeats per query over all 38 questions.
    assert report["timing"]["sample_count"] == 38 * 5
    assert report["judgments"]["judgment_sha256"] == judgments["judgment_sha256"]


def test_families_hash_and_frozen_questions_bound_to_report() -> None:
    index, questions, judgments = _committed_inputs()
    report = evaluate(
        index=index,
        questions=questions,
        judgments=judgments,
        corpus_kind="synthetic",
        build_time_ms=1.0,
        index_bytes=1,
        index_sha256="0" * 64,
    )
    inputs = report["inputs"]
    assert (
        inputs["families_sha256"]
        == hashlib.sha256(canonical_json(judgments["source_families"]).encode("utf-8")).hexdigest()
    )
    assert inputs["benchmark_version"] == judgments["benchmark_version"]
    assert inputs["manifest_digest"] == index.manifest_digest
    # Every frozen question is bound with its text, split and class.
    by_id = {q["id"]: q for q in questions}
    for record in report["per_query"]:
        frozen = by_id[record["question_id"]]
        assert record["question"] == frozen["text"]
        assert record["split"] == frozen["split"]
        assert record["class"] == frozen["class"]


def test_development_scoring_excludes_held_out() -> None:
    """Development execution must never score held-out questions."""
    index, questions, judgments = _committed_inputs()
    report = evaluate(
        index=index,
        questions=questions,
        judgments=judgments,
        corpus_kind="synthetic",
        build_time_ms=1.0,
        index_bytes=1,
        index_sha256="0" * 64,
        splits=("development",),
    )
    assert report["splits_scored"] == ["development"]
    assert all(record["split"] == "development" for record in report["per_query"])
    assert "held_out" not in report["metrics"]
    held_ids = {q["id"] for q in questions if q["split"] == "held_out"}
    assert not held_ids & {record["question_id"] for record in report["per_query"]}


def test_inputs_validated_before_any_scoring() -> None:
    """The full frozen inputs are validated before development runs alone."""
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    first = next(iter(tampered["judgments"]))
    first_passage = next(iter(tampered["judgments"][first]))
    tampered["judgments"][first]["0" * 64 + ":ghost:0:9"] = 2
    del tampered["judgments"][first][first_passage]
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="dangling passage ID"):
        evaluate(
            index=index,
            questions=questions,
            judgments=tampered,
            corpus_kind="synthetic",
            build_time_ms=1.0,
            index_bytes=1,
            index_sha256="0" * 64,
            splits=("development",),
        )


def test_missing_source_families_rejected() -> None:
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    tampered["source_families"].pop("syn-larkspur-garden")
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="source_families"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_extra_source_families_rejected() -> None:
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    tampered["source_families"]["syn-ghost"] = "ghost-family"
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="source_families"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_cross_split_family_rejected() -> None:
    """The same family judged in both splits must be rejected, even via
    distinct source IDs (document separation is not family separation)."""
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    # Re-point a development judgment at the other document of the same
    # entity family now judged for held-out: family spans both splits.
    held_pid = next(pid for pid in sorted(index.passages) if "syn-riverton-tramway" in pid)
    grades = tampered["judgments"]["dev-obs-open"]
    grades.pop(next(iter(grades)))
    grades[held_pid] = 2
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="famil"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_control_family_in_wrong_split_rejected() -> None:
    """A control linked to a family must sit in that family's split."""
    index, questions, judgments = _committed_inputs()
    tampered_questions = copy.deepcopy(questions)
    for question in tampered_questions:
        if question["id"] == "ctrl-dev-architect":
            question["family"] = "larkspur-garden"  # held-out family
    with pytest.raises(EvaluationError, match="control"):
        validate_evaluation_inputs(index, tampered_questions, judgments)


def test_control_family_must_exist() -> None:
    index, questions, judgments = _committed_inputs()
    tampered_questions = copy.deepcopy(questions)
    for question in tampered_questions:
        if question["id"] == "ctrl-dev-architect":
            question["family"] = "no-such-family"
    with pytest.raises(EvaluationError, match="famil"):
        validate_evaluation_inputs(index, tampered_questions, judgments)


def test_split_minimums_enforced() -> None:
    index, questions, judgments = _committed_inputs()
    trimmed = [q for q in questions if q["id"] != "held-tram-closed"]
    with pytest.raises(EvaluationError, match="requires at least 10"):
        validate_evaluation_inputs(index, trimmed, judgments)


def test_dangling_judgment_rejected() -> None:
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    first = next(iter(tampered["judgments"]))
    first_passage = next(iter(tampered["judgments"][first]))
    tampered["judgments"][first]["0" * 64 + ":ghost:0:9"] = 2
    del tampered["judgments"][first][first_passage]
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="dangling passage ID"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_answerable_without_positive_judgment_rejected() -> None:
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    grades = tampered["judgments"]["dev-obs-open"]
    for pid in list(grades):
        grades[pid] = 0
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="no positive judgment"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_unanswerable_with_judgments_rejected() -> None:
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    pid = sorted(index.passages)[0]
    tampered["judgments"]["ctrl-dev-architect"] = {pid: 2}
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="unanswerable question .* must not carry judgments"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_judgments_dangling_question_rejected() -> None:
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    tampered["judgments"]["ghost-question"] = {sorted(index.passages)[0]: 2}
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="unknown question"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_judgment_hash_mismatch_rejected() -> None:
    index, questions, judgments = _committed_inputs()
    tampered = copy.deepcopy(judgments)
    tampered["rubric"] = "a different rubric"
    with pytest.raises(EvaluationError, match="integrity hash"):
        load_judgments(_write_temp_judgments(tampered))


def test_middle_query_failure_is_recorded_and_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A query-local retrieval failure must not terminate the run."""
    index, questions, judgments = _committed_inputs()
    failing_id = "dev-reef-fish"
    original_ask = ask

    def failing_ask(inner_index: Any, question: str, k: int = 10) -> dict[str, Any]:
        if question == next(q["text"] for q in questions if q["id"] == failing_id):
            raise RetrievalError("injected query-local failure")
        return original_ask(inner_index, question, k)

    monkeypatch.setattr("app.retrieval.evaluation.ask", failing_ask)
    report = evaluate(
        index=index,
        questions=questions,
        judgments=judgments,
        corpus_kind="synthetic",
        build_time_ms=1.0,
        index_bytes=1,
        index_sha256="0" * 64,
    )
    assert report["status"] == "incomplete"
    failed_ids = {failure["question_id"] for failure in report["failures"]}
    assert failing_id in failed_ids
    dev = report["metrics"]["development"]
    assert dev["failed_queries"] >= 1
    assert dev["answerable_evaluated"] == dev["answerable_questions"] - 1
    assert dev["answerable_questions"] == 20
    # Remaining queries were still scored.
    assert any(
        record["question_id"] != failing_id and record["split"] == "development"
        for record in report["per_query"]
    )
    # Held-out scoring continued after the development failure.
    assert report["metrics"]["held_out"]["failed_queries"] == 0


def test_blank_question_is_query_local_failure_with_nonzero_exit(tmp_path: Path) -> None:
    """A blank frozen question is a usage error recorded per query, not fatal."""
    report_path = tmp_path / "report.json"
    questions_path = tmp_path / "questions.json"
    document = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))
    document["questions"][0]["text"] = "   "
    questions_path.write_text(json.dumps(document), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.retrieval.cli",
            "evaluate",
            "--corpus",
            str(FIXTURES / "corpus"),
            "--questions",
            str(questions_path),
            "--judgments",
            str(FIXTURES / "judgments.json"),
            "--report",
            str(report_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "incomplete"
    assert report["failures"]


def test_cli_evaluate_with_explicit_local_paths(tmp_path: Path) -> None:
    """Path overrides with local fixture copies; reports stay separate."""
    local = tmp_path / "local-benchmark"
    (local / "corpus").mkdir(parents=True)
    for path in (FIXTURES / "corpus").rglob("*"):
        if path.is_file():
            target = local / "corpus" / path.relative_to(FIXTURES / "corpus")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    for name in ("questions.json", "judgments.json"):
        (local / name).write_bytes((FIXTURES / name).read_bytes())
    report_path = tmp_path / "reports" / "local-report.json"
    index_out = tmp_path / "reports" / "local-index.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.retrieval.cli",
            "evaluate",
            "--corpus",
            str(local / "corpus"),
            "--questions",
            str(local / "questions.json"),
            "--judgments",
            str(local / "judgments.json"),
            "--report",
            str(report_path),
            "--index-out",
            str(index_out),
            "--corpus-kind",
            "local-copy",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["corpus"]["kind"] == "local-copy"
    assert report["status"] == "complete"
    assert index_out.exists()
    summary = json.loads(proc.stdout)
    assert summary["report_path"] == str(report_path)


def _rehash(judgments: dict) -> str:
    payload = {k: v for k, v in judgments.items() if k != "judgment_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _write_temp_judgments(judgments: dict) -> Path:
    import tempfile

    handle = tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False)
    with handle:
        handle.write(json.dumps(judgments))
    return Path(handle.name)
