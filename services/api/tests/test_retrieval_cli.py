"""End-to-end CLI integration tests for Phase 02 retrieval (offline)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import corpuskit

API_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = API_DIR.parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "retrieval"

SOURCES = [
    {
        "source_id": "s-observatory",
        "text": "Starlight Hill Observatory opened in 1998 after a decade of planning.",
        "source_url": "https://observatory.example.invalid/history",
    },
    {"source_id": "s-unrelated", "text": "The harbor pilot boat runs on diesel."},
]


def run_cli(*args: str, cwd: Path = API_DIR) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "app.retrieval.cli", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_build_search_ask_show_happy_path(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpuskit.write_corpus(corpus_dir, SOURCES)
    index_path = tmp_path / "index.json"
    manifest = str(corpus_dir / "manifest.json")

    built = run_cli("build", "--corpus", str(corpus_dir), "--index", str(index_path))
    assert built.returncode == 0, built.stderr
    built_doc = json.loads(built.stdout)
    assert built_doc["built"] is True
    assert built_doc["passage_count"] == 2

    found = run_cli(
        "search",
        "--index",
        str(index_path),
        "--manifest",
        manifest,
        "--query",
        "When did Starlight Hill Observatory open?",
    )
    assert found.returncode == 0, found.stderr
    results = json.loads(found.stdout)["results"]
    assert results[0]["passage_id"].endswith("s-observatory:0:69")
    assert "excerpt" in results[0] and "source_url" in results[0]
    assert results[0]["start"] == 0 and results[0]["end"] == 69

    asked = run_cli(
        "ask",
        "--index",
        str(index_path),
        "--manifest",
        manifest,
        "--question",
        "When did Starlight Hill Observatory open?",
    )
    assert asked.returncode == 0, asked.stderr
    draft = json.loads(asked.stdout)
    assert draft["status"] == "answered"
    assert "1998" in draft["answer"]

    shown = run_cli(
        "show",
        "--index",
        str(index_path),
        "--manifest",
        manifest,
        "--passage-id",
        draft["citations"][0]["passage_id"],
    )
    assert shown.returncode == 0, shown.stderr
    record = json.loads(shown.stdout)
    assert record["digest_verified"] is True
    assert record["text"] == draft["answer"]


def test_ask_abstention_is_not_an_error(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpuskit.write_corpus(corpus_dir, SOURCES)
    index_path = tmp_path / "index.json"
    run_cli("build", "--corpus", str(corpus_dir), "--index", str(index_path))
    asked = run_cli(
        "ask",
        "--index",
        str(index_path),
        "--manifest",
        str(corpus_dir / "manifest.json"),
        "--question",
        "Which playwrights staged Threnody?",
    )
    assert asked.returncode == 0, asked.stderr
    draft = json.loads(asked.stdout)
    assert draft["status"] == "abstained"
    assert draft["answer"] is None and draft["citations"] == []


def test_blank_question_is_usage_error(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpuskit.write_corpus(corpus_dir, SOURCES)
    index_path = tmp_path / "index.json"
    run_cli("build", "--corpus", str(corpus_dir), "--index", str(index_path))
    asked = run_cli(
        "ask",
        "--index",
        str(index_path),
        "--manifest",
        str(corpus_dir / "manifest.json"),
        "--question",
        "   ",
    )
    assert asked.returncode == 2
    assert "usage error" in asked.stderr


def test_invalid_k_is_usage_error(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpuskit.write_corpus(corpus_dir, SOURCES)
    index_path = tmp_path / "index.json"
    run_cli("build", "--corpus", str(corpus_dir), "--index", str(index_path))
    found = run_cli(
        "search",
        "--index",
        str(index_path),
        "--manifest",
        str(corpus_dir / "manifest.json"),
        "--query",
        "tea",
        "--k",
        "101",
    )
    assert found.returncode == 2
    assert "usage error" in found.stderr


def test_stale_manifest_is_data_error(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    manifest_path = corpuskit.write_corpus(corpus_dir, SOURCES)
    index_path = tmp_path / "index.json"
    run_cli("build", "--corpus", str(corpus_dir), "--index", str(index_path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"][0]["title"] = "A changed title"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    found = run_cli(
        "search",
        "--index",
        str(index_path),
        "--manifest",
        str(manifest_path),
        "--query",
        "observatory",
    )
    assert found.returncode == 1
    assert "stale index" in found.stderr


def test_tampered_index_is_data_error(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpuskit.write_corpus(corpus_dir, SOURCES)
    index_path = tmp_path / "index.json"
    run_cli("build", "--corpus", str(corpus_dir), "--index", str(index_path))
    document = json.loads(index_path.read_text(encoding="utf-8"))
    pid = next(iter(document["passages"]))
    document["passages"][pid]["text"] = "tampered text"
    index_path.write_text(json.dumps(document), encoding="utf-8")
    shown = run_cli(
        "show",
        "--index",
        str(index_path),
        "--manifest",
        str(corpus_dir / "manifest.json"),
        "--passage-id",
        pid,
    )
    assert shown.returncode == 1
    assert "corrupt" in shown.stderr or "digest" in shown.stderr


def test_double_build_is_byte_reproducible(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpuskit.write_corpus(corpus_dir, SOURCES)
    first, second = tmp_path / "one.json", tmp_path / "two.json"
    run_cli("build", "--corpus", str(corpus_dir), "--index", str(first))
    run_cli("build", "--corpus", str(corpus_dir), "--index", str(second))
    assert _sha(first) == _sha(second)
    # Ordered top ten IDs and scores must also match.
    query = "When did Starlight Hill Observatory open?"
    a = _search(first, corpus_dir, query)
    b = _search(second, corpus_dir, query)
    assert [(r["passage_id"], r["score"]) for r in a] == [(r["passage_id"], r["score"]) for r in b]


def test_demo_on_committed_fixtures() -> None:
    proc = run_cli("demo", "--corpus", str(FIXTURES / "corpus"))
    assert proc.returncode == 0, proc.stderr
    document = json.loads(proc.stdout)
    assert document["known_question_opens_exact_source"] is True
    assert document["unrelated_question_abstains"] is True
    assert document["known_question"]["status"] == "answered"
    assert "1998" in document["known_question"]["answer"]
    assert document["unrelated_question"]["status"] == "abstained"


def test_evaluate_on_committed_fixtures(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    proc = run_cli(
        "evaluate",
        "--corpus",
        str(FIXTURES / "corpus"),
        "--questions",
        str(FIXTURES / "questions.json"),
        "--judgments",
        str(FIXTURES / "judgments.json"),
        "--report",
        str(report_path),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "complete"
    assert report["metrics"]["development"]["answerable_questions"] == 20
    assert report["metrics"]["held_out"]["answerable_questions"] == 10
    assert report["metrics"]["development"]["unanswerable_controls"] == 5
    assert report["metrics"]["held_out"]["unanswerable_controls"] == 3
    assert report["failures"] == []
    assert report["local_generator_comparison"]["status"] == "not_run"
    summary = json.loads(proc.stdout)
    assert summary["status"] == "complete"


def test_evaluate_development_split_only(tmp_path: Path) -> None:
    report_path = tmp_path / "dev-report.json"
    proc = run_cli(
        "evaluate",
        "--corpus",
        str(FIXTURES / "corpus"),
        "--questions",
        str(FIXTURES / "questions.json"),
        "--judgments",
        str(FIXTURES / "judgments.json"),
        "--report",
        str(report_path),
        "--splits",
        "development",
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["splits_scored"] == ["development"]
    assert "held_out" not in report["metrics"]
    assert all(record["split"] == "development" for record in report["per_query"])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _search(index: Path, corpus_dir: Path, query: str) -> list[dict]:
    proc = run_cli(
        "search",
        "--index",
        str(index),
        "--manifest",
        str(corpus_dir / "manifest.json"),
        "--query",
        query,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)["results"]
