"""Model-free contract tests for the Phase 04 ranking harness."""

from __future__ import annotations

import gzip
import io
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from app.neural_ranking import RankingError, artifacts, cli, pilot
from app.neural_ranking.backends import FakeEncoder, FakeScorer
from app.neural_ranking.dense import build_dense, load_dense, rank_scores, validate_vectors
from app.neural_ranking.evaluation import Runtime, evaluate_split, recall_at, rerank
from app.neural_ranking.fusion import (
    freeze_candidates,
    reciprocal_rank_fusion,
    require_same_candidates,
    verify_candidates,
)
from app.neural_ranking.run_manifest import claim_held_out, require_frozen
from app.neural_ranking.settings import digest, load_settings
from app.neural_ranking.training import seeded_order, softplus_loss
from app.retrieval.corpus import load_corpus
from app.retrieval.errors import UsageError
from app.retrieval.evaluation import load_judgments, load_questions, validate_evaluation_inputs
from app.retrieval.ranking import RetrievalIndex, build_index

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "retrieval"


def _index() -> RetrievalIndex:
    sources, manifest = load_corpus(FIXTURES / "corpus" / "manifest.json")
    return build_index(sources, manifest)


def _runtime(tmp_path: Path, scorers: dict[str, Any], encoder: Any = None) -> Runtime:
    index = _index()
    encoder = encoder or FakeEncoder()
    dense = build_dense(index, encoder, tmp_path / "cache")
    return Runtime(index, dense, encoder, scorers, load_settings())


def test_fusion_hand_calculated_with_missing_and_tied_hits() -> None:
    fused = reciprocal_rank_fusion([["b", "a"], ["a", "b"], ["c"]], 60)
    both = 1 / 61 + 1 / 62
    assert [pid for pid, _ in fused] == ["a", "b", "c"]  # a and b tie: ascending ID
    assert fused[0][1] == pytest.approx(both)
    assert fused[1][1] == pytest.approx(both)
    assert fused[2][1] == pytest.approx(1 / 61)


def test_fusion_preserves_unicode_ids_and_rejects_duplicates() -> None:
    ids = ["snap:caf\u00e9:0:4", "snap:cafe\u0301:0:4", "snap:\U0001f680:0:4"]
    assert sorted(pid for pid, _ in reciprocal_rank_fusion([ids], 60)) == sorted(ids)
    with pytest.raises(RankingError):
        reciprocal_rank_fusion([["a", "a"]], 60)


def test_rank_scores_ties_and_nonfinite() -> None:
    assert [p for p, _ in rank_scores(["b", "a"], [1.0, 1.0], 2)] == ["a", "b"]
    with pytest.raises(RankingError):
        rank_scores(["a"], [float("nan")], 1)


def test_invalid_vectors_are_rejected() -> None:
    with pytest.raises(RankingError):
        validate_vectors([[1.0]], 1, 2)
    with pytest.raises(RankingError):
        validate_vectors([[float("inf"), 0.0]], 1, 2)
    with pytest.raises(RankingError):
        validate_vectors([], 1, 2)


def test_stale_and_corrupt_cache_are_rejected(tmp_path: Path) -> None:
    index = _index()
    build_dense(index, FakeEncoder(), tmp_path / "cache")

    class OtherRevision(FakeEncoder):
        def identity(self) -> dict[str, Any]:
            return {**super().identity(), "model_revision": "other"}

    with pytest.raises(RankingError, match="stale"):
        load_dense(index, OtherRevision(), tmp_path / "cache")
    blob = tmp_path / "cache.bin"
    blob.write_bytes(blob.read_bytes()[:-4] + b"\x00\x00\x80\x7f")
    with pytest.raises(RankingError, match="digest"):
        load_dense(index, FakeEncoder(), tmp_path / "cache")


def test_candidates_freeze_and_parity() -> None:
    frozen = freeze_candidates({"q": [("a", 0.2), ("b", 0.1), ("c", 0.05)]}, 2)
    verify_candidates(frozen)
    assert [c["passage_id"] for c in frozen["queries"][0]["candidates"]] == ["a", "b"]
    frozen["queries"][0]["candidates"].reverse()
    with pytest.raises(RankingError):
        verify_candidates(frozen)
    for bad in (["a"], ["a", "a"], ["a", "c"], ["a", "b", "c"]):
        with pytest.raises(RankingError):
            require_same_candidates(["a", "b"], bad)


def test_rerank_ties_keep_fused_order() -> None:
    index = _index()
    candidates = list(reversed(index.passage_ids_sorted))[:5]

    class Constant(FakeScorer):
        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            return [1.0] * len(passages)

    assert rerank(index, Constant(), "q", candidates) == candidates


def test_recall_at_cutoffs() -> None:
    assert recall_at(["x", "a"], {"a": 2, "b": 1, "x": 0}, 2) == 0.5
    assert recall_at(["x", "a"], {"a": 2}, 1) == 0.0


def test_development_never_touches_held_out_and_counts_failures(tmp_path: Path) -> None:
    questions = load_questions(FIXTURES / "questions.json")
    judgments = load_judgments(FIXTURES / "judgments.json")
    seen: list[str] = []

    class Recording(FakeEncoder):
        def encode(self, texts: Sequence[str]) -> tuple[list[list[float]], int]:
            seen.extend(texts)
            return super().encode(texts)

    failing = next(q for q in questions if q["split"] == "development")

    class Flaky(FakeScorer):
        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            seen.append(query)
            if query == failing["text"]:
                raise UsageError("synthetic failure")
            return super().score(query, passages)

    runtime = _runtime(tmp_path, {"stock": Flaky()}, Recording())
    graded = validate_evaluation_inputs(runtime.index, questions, judgments)
    result = evaluate_split(runtime, questions, graded, "development")
    held_out = {q["text"] for q in questions if q["split"] == "held_out"}
    assert not held_out & set(seen)
    assert result["failures"] == [
        {"question_id": failing["id"], "stage": "stock", "error": "synthetic failure"}
    ]
    summary = result["summary"]
    assert summary["arms"]["stock"]["queries"] == summary["arms"]["fused"]["queries"] - 1
    assert summary["controls_evaluated"] == sum(
        q["split"] == "development" and q["class"] == "unanswerable" for q in questions
    )


def test_toy_pairwise_loss_ordering_and_seeded_order() -> None:
    assert softplus_loss([2.0], [0.0]) < softplus_loss([0.0], [0.0]) < softplus_loss([0.0], [2.0])
    assert softplus_loss([0.0], [0.0]) == pytest.approx(0.693147, abs=1e-6)
    assert softplus_loss([0.0], [1000.0]) == pytest.approx(1000.0)
    assert seeded_order(50, 42) == seeded_order(50, 42) != seeded_order(50, 43)


def _lines(count: int) -> list[str]:
    return [f"Query {i}\tpositive {i} {j}\tnegative {i} {j}" for i in range(count) for j in (0, 1)]


def test_pilot_is_order_independent_disjoint_and_excludes_evaluation_text() -> None:
    lines = _lines(40) + ["  QUERY   0 \tp\tn", "broken"]
    excluded_query = {pilot.normalize("query 1")}
    excluded_passage = {pilot.normalize("positive 2 0"), pilot.normalize("positive 2 1")}
    first = pilot.sample_pilot(lines, 42, 20, 5, excluded_query, excluded_passage)
    second = pilot.sample_pilot(lines[::-1], 42, 20, 5, excluded_query, excluded_passage)
    assert [r["group"] for r in first[0]] == [r["group"] for r in second[0]]
    train_groups = {r["group"] for r in first[0]}
    validation_groups = {r["group"] for r in first[1]}
    assert len(train_groups) == 20 and len(validation_groups) == 5
    assert not train_groups & validation_groups
    assert not {"query 1", "query 2"} & (train_groups | validation_groups)
    assert first[2]["malformed_rows"] == 1
    with pytest.raises(RankingError, match="eligible"):
        pilot.sample_pilot(_lines(3), 42, 20, 5, set(), set())


def test_truncated_archive_prefix_is_explicit(tmp_path: Path) -> None:
    content = "".join(line + "\n" for line in _lines(20000)).encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo("triples.tsv")
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))
    path = tmp_path / "triples.tar.gz"
    path.write_bytes(buffer.getvalue())
    assert len(list(pilot.read_tsv_lines(path))) == 40000
    path.write_bytes(buffer.getvalue()[: len(buffer.getvalue()) // 2])
    with pytest.raises(RankingError):
        list(pilot.read_tsv_lines(path))
    partial = list(pilot.read_tsv_lines(path, allow_truncated=True))
    assert 0 < len(partial) < 40000
    assert all(len(line.split("\t")) == 3 for line in partial)
    plain = tmp_path / "rows.tsv.gz"
    plain.write_bytes(gzip.compress(b"a\tb\tc\n"))
    assert list(pilot.read_tsv_lines(plain)) == ["a\tb\tc"]


def test_unapproved_and_drifted_artifacts_are_blocked(tmp_path: Path) -> None:
    ledger = tmp_path / "artifacts.json"
    ledger.write_text('{"artifacts": {"m": {"approved": false}}}')
    with pytest.raises(RankingError, match="BLOCKED"):
        artifacts.approved_entry("m", ledger)
    target = tmp_path / "f"
    target.write_bytes(b"abc")
    record = {"size": 3, "git_sha1": artifacts.git_blob_sha1(b"abc")}
    artifacts.verify_file(target, record)
    target.write_bytes(b"abd")
    with pytest.raises(RankingError, match="digest drift"):
        artifacts.verify_file(target, record)


def test_held_out_requires_matching_manifest_and_runs_once(tmp_path: Path) -> None:
    state = {"code": "a"}
    manifest = {**state, "manifest_sha256": digest(state)}
    require_frozen(manifest, state)
    with pytest.raises(RankingError, match="drift"):
        require_frozen(manifest, {"code": "b"})
    claim_held_out(tmp_path / "used", "x")
    with pytest.raises(RankingError, match="already ran"):
        claim_held_out(tmp_path / "used", "x")
    assert (
        cli.main(
            [
                "eval",
                "--held-out",
                "--backend",
                "fake",
                "--corpus-kind",
                "synthetic",
                "--corpus",
                str(FIXTURES / "corpus"),
                "--out",
                str(tmp_path),
            ]
        )
        == 2
    )


def test_default_import_path_does_not_load_optional_dependencies() -> None:
    import subprocess
    import sys

    code = (
        "import sys, app.main, app.neural_ranking.cli;"
        "assert not {'torch','transformers','safetensors'} & set(sys.modules)"
    )
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)
