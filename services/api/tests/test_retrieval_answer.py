"""Extractive answers, abstention, span reopening and v1 bundle reuse."""

from __future__ import annotations

import json
from pathlib import Path

import corpuskit
import pytest

from app.errors import BundleValidationError
from app.retrieval.answer import ask, passage_only_bundle, show
from app.retrieval.corpus import load_corpus
from app.retrieval.errors import RetrievalError, UsageError
from app.retrieval.ranking import build_index, load_index
from app.validate import check, validate_document

SOURCES = [
    {
        "source_id": "s-observatory",
        "text": "Starlight Hill Observatory opened in 1998 after a decade of planning.",
        "source_url": "https://observatory.example.invalid/history",
    },
    {"source_id": "s-unrelated", "text": "The harbor pilot boat runs on diesel."},
]


def make_index(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SOURCES)
    loaded, digest = load_corpus(manifest_path)
    index = build_index(loaded, digest)
    index.write(tmp_path / "index.json")


def test_ask_returns_verbatim_unverified_extract(tmp_path: Path) -> None:
    make_index(tmp_path)
    index = load_index(tmp_path / "index.json")
    draft = ask(index, "When did Starlight Hill Observatory open?")
    assert draft["status"] == "answered"
    assert draft["mode"] == "extractive"
    assert (
        draft["answer"] == "Starlight Hill Observatory opened in 1998 after a decade of planning."
    )
    citation = draft["citations"][0]
    assert citation["source_url"] == "https://observatory.example.invalid/history"
    assert citation["start"] == 0
    assert citation["end"] == 69
    assert "not been automatically checked" in draft["note"].casefold()
    assert "support" in draft["note"].casefold()


def test_ask_abstains_on_zero_overlap(tmp_path: Path) -> None:
    make_index(tmp_path)
    index = load_index(tmp_path / "index.json")
    draft = ask(index, "Which playwrights staged Threnody?")
    assert draft["status"] == "abstained"
    assert draft["answer"] is None
    assert draft["citations"] == []


def test_ask_blank_question_is_usage_error(tmp_path: Path) -> None:
    make_index(tmp_path)
    index = load_index(tmp_path / "index.json")
    with pytest.raises(UsageError, match="blank"):
        ask(index, "  ")


def test_show_reopens_exact_span_and_verifies_digest(tmp_path: Path) -> None:
    make_index(tmp_path)
    index = load_index(tmp_path / "index.json")
    draft = ask(index, "When did Starlight Hill Observatory open?")
    pid = draft["citations"][0]["passage_id"]
    record = show(index, pid)
    assert record["digest_verified"] is True
    assert record["text"] == draft["answer"]
    assert record["start"] == 0 and record["end"] == 69
    assert record["passage_id"] == pid


def test_show_unknown_passage_is_data_error(tmp_path: Path) -> None:
    make_index(tmp_path)
    index = load_index(tmp_path / "index.json")
    with pytest.raises(RetrievalError, match="unknown passage ID"):
        show(index, "0" * 64 + ":nope:0:9")


def test_show_detects_tampered_passage_text(tmp_path: Path) -> None:
    make_index(tmp_path)
    index_path = tmp_path / "index.json"
    document = json.loads(index_path.read_text(encoding="utf-8"))
    pid = next(iter(document["passages"]))
    document["passages"][pid]["text"] = "tampered but same length text!!"
    index_path.write_text(json.dumps(document), encoding="utf-8")
    index = load_index(index_path)
    with pytest.raises(RetrievalError, match="digest drift"):
        show(index, pid)


def test_show_detects_tampered_source_text(tmp_path: Path) -> None:
    make_index(tmp_path)
    index_path = tmp_path / "index.json"
    document = json.loads(index_path.read_text(encoding="utf-8"))
    pid = next(iter(document["passages"]))
    source_id = document["passages"][pid]["source_id"]
    document["sources"][source_id]["source_text"] = (
        "Starlight Hill Observatory opened in 1999 after a decade of planning."
    )
    index_path.write_text(json.dumps(document), encoding="utf-8")
    index = load_index(index_path)
    with pytest.raises(RetrievalError, match="corrupt"):
        show(index, pid)


def test_passage_only_bundle_passes_v1_contract(tmp_path: Path) -> None:
    """A passage-only bundle with empty questions, claims and verdicts validates."""
    make_index(tmp_path)
    index = load_index(tmp_path / "index.json")
    pid = next(iter(index.passages))
    bundle = passage_only_bundle(index, pid, score=3.25)
    check(bundle)  # must not raise
    text = json.dumps(bundle, ensure_ascii=False)
    assert validate_document(text) == {"valid": True, "bundle": bundle}


def test_ask_validates_retrieved_passage_against_v1(tmp_path: Path) -> None:
    make_index(tmp_path)
    index_path = tmp_path / "index.json"
    # Corrupt the observatory passage text so it no longer equals its recorded
    # span; ask must refuse to return it as a draft answer.
    document = json.loads(index_path.read_text(encoding="utf-8"))
    pid = next(
        pid
        for pid, passage in document["passages"].items()
        if passage["source_id"] == "s-observatory"
    )
    document["passages"][pid]["text"] = "wrong slice text"
    index_path.write_text(json.dumps(document), encoding="utf-8")
    index = load_index(index_path)
    with pytest.raises(RetrievalError, match="v1 bundle contract"):
        ask(index, "When did Starlight Hill Observatory open?")


def test_bundle_validation_error_importable() -> None:
    # The draft-answer path relies on the shared v1 error machinery.
    assert issubclass(BundleValidationError, Exception)
