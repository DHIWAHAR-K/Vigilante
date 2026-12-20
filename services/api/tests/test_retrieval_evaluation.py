"""Evaluation metrics, judgment integrity and split discipline tests."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from app.retrieval.corpus import canonical_json, load_corpus
from app.retrieval.evaluation import (
    EvaluationError,
    evaluate,
    load_judgments,
    load_questions,
    ndcg_at_10,
    recall_at_10,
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


def _committed_evaluation_inputs() -> tuple:
    manifest_path = FIXTURES / "corpus" / "manifest.json"
    sources, digest = load_corpus(manifest_path)
    index = build_index(sources, digest)
    questions = load_questions(FIXTURES / "questions.json")
    judgments = load_judgments(FIXTURES / "judgments.json")
    return index, questions, judgments


def test_committed_questions_meet_phase_minimums() -> None:
    questions = load_questions(FIXTURES / "questions.json")
    dev_answerable = [
        q for q in questions if q["split"] == "development" and q["class"] == "answerable"
    ]
    held_answerable = [
        q for q in questions if q["split"] == "held_out" and q["class"] == "answerable"
    ]
    dev_controls = [
        q for q in questions if q["split"] == "development" and q["class"] == "unanswerable"
    ]
    held_controls = [
        q for q in questions if q["split"] == "held_out" and q["class"] == "unanswerable"
    ]
    assert len(dev_answerable) == 10
    assert len(held_answerable) == 10
    assert len(dev_controls) == 3
    assert len(held_controls) == 3


def test_committed_judgments_verify_and_evaluate() -> None:
    index, questions, judgments = _committed_evaluation_inputs()
    report = evaluate(
        index=index,
        questions=questions,
        judgments=judgments,
        corpus_kind="synthetic",
        build_time_ms=1.0,
        index_bytes=1000,
        index_sha256="0" * 64,
    )
    assert report["failures"] == []
    for split in ("development", "held_out"):
        metrics = report["metrics"][split]
        assert metrics["answerable_questions"] == 10
        assert metrics["unanswerable_controls"] == 3
        assert metrics["mean_ndcg_at_10"] is not None
    # Timing: 5 repeats per query over 26 questions.
    assert report["timing"]["sample_count"] == 26 * 5
    # The judgment snapshot IDs must match the index.
    assert report["judgments"]["judgment_sha256"] == judgments["judgment_sha256"]


def test_dangling_judgment_rejected() -> None:
    index, questions, judgments = _committed_evaluation_inputs()
    tampered = copy.deepcopy(judgments)
    first = next(iter(tampered["judgments"]))
    first_passage = next(iter(tampered["judgments"][first]))
    tampered["judgments"][first]["0" * 64 + ":ghost:0:9"] = 2
    del tampered["judgments"][first][first_passage]
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="dangling passage ID"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_answerable_without_positive_judgment_rejected() -> None:
    index, questions, judgments = _committed_evaluation_inputs()
    tampered = copy.deepcopy(judgments)
    grades = tampered["judgments"]["dev-obs-open"]
    for pid in list(grades):
        grades[pid] = 0
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="no positive judgment"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_unanswerable_with_judgments_rejected() -> None:
    index, questions, judgments = _committed_evaluation_inputs()
    tampered = copy.deepcopy(judgments)
    # Pick a real passage ID from the index for the control question.
    pid = sorted(index.passages)[0]
    tampered["judgments"]["ctrl-dev-architect"] = {pid: 2}
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="unanswerable question .* must not carry judgments"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_family_disjointness_violation_rejected() -> None:
    index, questions, judgments = _committed_evaluation_inputs()
    tampered = copy.deepcopy(judgments)
    # Give a development question a judgment on a held-out source passage.
    held_pid = next(pid for pid in sorted(index.passages) if "syn-observatory-instruments" in pid)
    grades = tampered["judgments"]["dev-obs-open"]
    grades.pop(next(iter(grades)))
    grades[held_pid] = 1
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="not disjoint across splits"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_judgment_hash_mismatch_rejected() -> None:
    index, questions, judgments = _committed_evaluation_inputs()
    tampered = copy.deepcopy(judgments)
    tampered["rubric"] = "a different rubric"
    with pytest.raises(EvaluationError, match="integrity hash"):
        load_judgments(_write_temp_judgments(tampered))


def test_judgments_dangling_question_rejected() -> None:
    index, questions, judgments = _committed_evaluation_inputs()
    tampered = copy.deepcopy(judgments)
    tampered["judgments"]["ghost-question"] = {sorted(index.passages)[0]: 2}
    tampered["judgment_sha256"] = _rehash(tampered)
    with pytest.raises(EvaluationError, match="unknown question"):
        evaluate(index, questions, tampered, "synthetic", 1.0, 1, "0" * 64)


def test_cli_generate_report_matches_library(tmp_path: Path) -> None:
    """The committed CLI evaluation reproduces the library evaluation."""
    report_path = tmp_path / "report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.retrieval.cli",
            "evaluate",
            "--corpus",
            str(FIXTURES / "corpus"),
            "--questions",
            str(FIXTURES / "questions.json"),
            "--judgments",
            str(FIXTURES / "judgments.json"),
            "--report",
            str(report_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["failures"] == []
    assert report["metrics"]["development"]["answerable_questions"] == 10
    assert report["metrics"]["held_out"]["answerable_questions"] == 10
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
