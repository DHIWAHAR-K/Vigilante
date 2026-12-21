"""Draft retrieval transport tests for the Phase 03 viewer surface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import corpuskit
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.main import create_app
from app.retrieval.answer import ask, show
from app.retrieval.corpus import load_corpus
from app.retrieval.ranking import build_index, load_index
from app.retrieval.service import RetrievalConfig, RetrievalRuntime
from app.retrieval.viewer_index import prepare

API_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = API_DIR.parents[1]
CONTRACT = REPO_ROOT / "contracts" / "retrieval" / "v1"
SCHEMA = CONTRACT / "transport.schema.json"
EXAMPLES = CONTRACT / "examples"

SOURCES = [
    {
        "source_id": "s-observatory",
        "title": "Observatory history",
        "text": "Starlight Hill Observatory opened in 1998 after a decade of planning.",
        "source_url": "https://observatory.example.invalid/history",
    },
    {
        "source_id": "s-unrelated",
        "title": "Harbor notes",
        "text": "The harbor pilot boat runs on diesel.",
    },
]


def _build_corpus(tmp_path: Path, sources: list[dict[str, Any]] | None = None) -> tuple[Path, Path]:
    corpus_dir = tmp_path / "corpus"
    manifest = corpuskit.write_corpus(corpus_dir, sources or SOURCES, manifest_name="manifest.json")
    loaded, digest = load_corpus(manifest)
    index = build_index(loaded, digest)
    index_path = tmp_path / "index.json"
    index.write(index_path)
    return manifest, index_path


def _app_for(manifest: Path, index_path: Path) -> TestClient:
    runtime = RetrievalRuntime(RetrievalConfig(manifest_path=manifest, index_path=index_path))
    return TestClient(create_app(runtime))


def _run_cli(*arguments: str) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, "-m", "app.retrieval.cli", *arguments],
        cwd=API_DIR,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _asks(client: TestClient, question: str) -> tuple[list[dict[str, Any]], Any]:
    response = client.post("/v1/ask", json={"question": question})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    return events, response


def test_ask_stream_matches_cli_for_known_and_zero_overlap(tmp_path: Path) -> None:
    manifest, index_path = _build_corpus(tmp_path)
    client = _app_for(manifest, index_path)
    index = load_index(index_path)
    known = "When did Starlight Hill Observatory open?"
    unknown = "Which playwrights staged Threnody?"

    events, _ = _asks(client, known)
    assert [event["type"] for event in events] == ["started", "result"]
    result = events[1]["result"]
    cli = _run_cli(
        "ask",
        "--index",
        str(index_path),
        "--manifest",
        str(manifest),
        "--question",
        known,
    )
    assert result["status"] == cli["status"] == "answered"
    assert result["answer"] == cli["answer"] == ask(index, known)["answer"]
    assert result["answer_sha256"] == cli["answer_sha256"]
    assert result["citations"][0]["passage_id"] == cli["citations"][0]["passage_id"]
    assert result["citations"][0]["start"] == cli["citations"][0]["start"]
    assert result["citations"][0]["end"] == cli["citations"][0]["end"]
    assert result["citations"][0]["score"] == cli["citations"][0]["retrieval_score"]
    assert result["citations"][0]["title"] == "Observatory history"

    events, _ = _asks(client, unknown)
    result = events[1]["result"]
    cli = _run_cli(
        "ask",
        "--index",
        str(index_path),
        "--manifest",
        str(manifest),
        "--question",
        unknown,
    )
    assert result["status"] == cli["status"] == "abstained"
    assert result["answer"] is None
    assert result["citations"] == cli["citations"] == []


def test_stream_starts_with_corpus_identity_and_no_store(tmp_path: Path) -> None:
    manifest, index_path = _build_corpus(tmp_path)
    client = _app_for(manifest, index_path)
    events, response = _asks(client, "When did Starlight Hill Observatory open?")
    started = events[0]
    assert started["seq"] == 0
    assert started["type"] == "started"
    assert started["corpus"]["name"] == "test-corpus"
    assert len(started["corpus"]["manifest_digest"]) == 64
    assert started["corpus"]["source_count"] == 2
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("", 422),
        ('{"question":"   "}', 422),
        ('{"question":"' + "x" * 501 + '"}', 422),
        ('{"question":7}', 422),
        ('{"question":"ok","extra":true}', 422),
        ('{"question":"ok"', 422),
        ('["question"]', 422),
    ],
)
def test_ask_rejects_invalid_input_before_streaming(
    tmp_path: Path, content: str, expected: int
) -> None:
    manifest, index_path = _build_corpus(tmp_path)
    client = _app_for(manifest, index_path)
    response = client.post("/v1/ask", content=content, headers={"content-type": "application/json"})
    assert response.status_code == expected
    assert response.json()["error"]["code"] == "E_ASK_REQUEST"
    assert "question" in response.json()["error"]["message"].casefold()


def test_ask_accepts_five_hundred_code_points_without_streaming_tokens(tmp_path: Path) -> None:
    manifest, index_path = _build_corpus(tmp_path)
    client = _app_for(manifest, index_path)
    question = "a" * 500
    events, _ = _asks(client, question)
    assert [event["type"] for event in events] == ["started", "result"]
    assert events[1]["result"]["status"] in {"answered", "abstained"}


def test_terminal_error_event_after_streaming_begins(tmp_path: Path) -> None:
    manifest, index_path = _build_corpus(
        tmp_path,
        [
            {
                "source_id": "s-only",
                "title": "Only source",
                "text": "Starlight Hill Observatory opened in 1998.",
            }
        ],
    )
    document = json.loads(index_path.read_text(encoding="utf-8"))
    passage_id = next(iter(document["passages"]))
    document["passages"][passage_id]["text"] = "tampered but same length"
    index_path.write_text(json.dumps(document), encoding="utf-8")
    client = _app_for(manifest, index_path)
    events, _ = _asks(client, "When did Starlight Hill Observatory open?")
    assert [event["type"] for event in events] == ["started", "error"]
    assert events[1]["error"]["code"] == "E_RETRIEVAL_FAILED"
    assert events[1]["seq"] > events[0]["seq"]


def test_evidence_returns_exact_span_and_bounded_context(tmp_path: Path) -> None:
    text = ("abcdefghijklmnopqrstuvwxyz0123456789" * 50)[:1800]
    manifest, index_path = _build_corpus(
        tmp_path,
        [{"source_id": "s-long", "title": "Long source", "text": text}],
    )
    index = load_index(index_path)
    passage_id = next(pid for pid, passage in index.passages.items() if passage["start"] == 680)
    expected = show(index, passage_id)
    client = _app_for(manifest, index_path)
    response = client.get("/v1/evidence", params={"passage_id": passage_id})
    assert response.status_code == 200
    record = response.json()
    assert record["passage_id"] == passage_id
    assert record["source_id"] == "s-long"
    assert record["title"] == "Long source"
    assert record["text"] == expected["text"]
    assert record["text_sha256"] == expected["text_sha256"]
    assert len(record["before"]) == 200
    assert len(record["after"]) == 200
    assert record["before"] == text[480:680]
    assert record["after"] == text[1480:1680]
    assert "source_text" not in record
    assert response.headers["cache-control"] == "no-store"


def test_evidence_rejects_bad_input_unknown_and_corrupt(tmp_path: Path) -> None:
    manifest, index_path = _build_corpus(tmp_path)
    client = _app_for(manifest, index_path)
    assert client.get("/v1/evidence").status_code == 422
    assert client.get("/v1/evidence", params={"passage_id": "bad"}).status_code == 422
    assert (
        client.get(
            "/v1/evidence",
            params=[("passage_id", "a" * 64 + ":missing:0:1"), ("passage_id", "other")],
        ).status_code
        == 422
    )
    assert (
        client.get(
            "/v1/evidence",
            params={"passage_id": "a" * 64 + ":missing:0:1", "extra": "1"},
        ).status_code
        == 422
    )
    assert (
        client.get("/v1/evidence", params={"passage_id": "a" * 64 + ":missing:0:1"}).status_code
        == 404
    )

    index = load_index(index_path)
    pid = next(iter(index.passages))
    document = json.loads(index_path.read_text(encoding="utf-8"))
    source_id = document["passages"][pid]["source_id"]
    document["sources"][source_id]["source_text"] = "tampered canonical source"
    index_path.write_text(json.dumps(document), encoding="utf-8")
    corrupt_client = _app_for(manifest, index_path)
    response = corrupt_client.get("/v1/evidence", params={"passage_id": pid})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "E_EVIDENCE_CORRUPT"


def test_unavailable_and_stale_index_leave_health_and_validate_working(tmp_path: Path) -> None:
    unavailable = TestClient(create_app(RetrievalRuntime(None)))
    assert unavailable.get("/health").json() == {"status": "ok"}
    bundle = (REPO_ROOT / "tests" / "fixtures" / "valid" / "observatory.json").read_text(
        encoding="utf-8"
    )
    assert unavailable.post("/v1/validate", content=bundle).status_code == 200
    response = unavailable.post("/v1/ask", json={"question": "anything"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "E_RETRIEVAL_UNAVAILABLE"
    assert unavailable.get("/v1/evidence", params={"passage_id": "bad"}).status_code == 503

    manifest, index_path = _build_corpus(tmp_path)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["description"] = "a changed manifest means the index is stale"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    stale = TestClient(
        create_app(RetrievalRuntime(RetrievalConfig(manifest_path=manifest, index_path=index_path)))
    )
    assert stale.get("/health").json() == {"status": "ok"}
    assert stale.post("/v1/validate", content=bundle).status_code == 200
    assert stale.post("/v1/ask", json={"question": "anything"}).status_code == 503


def test_golden_transport_examples_validate_against_the_draft_schema() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for name in ("answered.ndjson", "abstained.ndjson", "error.ndjson"):
        for line in (EXAMPLES / name).read_text(encoding="utf-8").splitlines():
            validator.validate(json.loads(line))
    validator.validate(json.loads((EXAMPLES / "evidence.json").read_text(encoding="utf-8")))


def test_viewer_index_prepare_is_verified_and_deterministic(tmp_path: Path) -> None:
    corpus_dir = REPO_ROOT / "tests" / "fixtures" / "retrieval" / "corpus"
    index_path = tmp_path / "viewer" / "index.json"
    first = prepare(corpus_dir, index_path)
    first_bytes = index_path.read_bytes()
    second = prepare(corpus_dir, index_path)
    assert first == second
    assert index_path.read_bytes() == first_bytes
    assert first["corpus_name"] == "vigilante-synthetic-retrieval-v2"
    assert first["source_count"] == 9
    assert first["passage_count"] > 0
