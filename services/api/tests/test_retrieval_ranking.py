"""Ranking, BM25 scoring, index reproducibility and staleness tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import corpuskit
import pytest

from app.retrieval.corpus import load_corpus, read_manifest
from app.retrieval.errors import RetrievalError, UsageError
from app.retrieval.ranking import (
    DEFAULT_K,
    K1,
    B,
    RetrievalIndex,
    build_index,
    load_index,
    search,
    tokenize,
)

TWO_SOURCES = [
    {"source_id": "s-alpha", "text": "tea teapot"},
    {"source_id": "s-beta", "text": "coffee cup"},
]


def build(tmp_path: Path, sources: list[dict]) -> tuple[RetrievalIndex, Path]:
    manifest_path = corpuskit.write_corpus(tmp_path / "corpus", sources)
    loaded, digest = load_corpus(manifest_path)
    index = build_index(loaded, digest)
    index_path = tmp_path / "index.json"
    index.write(index_path)
    return index, index_path


def test_hand_calculated_bm25_score(tmp_path: Path) -> None:
    index, _ = build(tmp_path, TWO_SOURCES)
    hits = search(index, "tea")
    assert len(hits) == 1
    hit = hits[0]
    # Hand calculation. N = 2 passages, df(tea) = 1, so
    #   idf = ln(1 + (N - df + 0.5) / (df + 0.5)) = ln(1 + 1.5/1.5) = ln 2.
    # The passage has tf = 1 and length 2 with avg_length 2, so
    #   saturation = 1*(k1+1) / (1 + k1*(1 - b + b*2/2)) = 2.2 / 2.2 = 1.
    idf = math.log(2.0)
    saturation = 1.0 * (K1 + 1.0) / (1.0 + K1 * (1.0 - B + B * 2.0 / 2.0))
    assert saturation == pytest.approx(1.0)
    assert hit.score == pytest.approx(idf * saturation)
    assert hit.source_id == "s-alpha"


def test_hand_calculated_bm25_with_term_frequency(tmp_path: Path) -> None:
    sources = [
        {"source_id": "s-alpha", "text": "tea tea teapot"},
        {"source_id": "s-beta", "text": "coffee cup"},
    ]
    index, _ = build(tmp_path, sources)
    hits = search(index, "tea")
    # tf(tea) = 2, length 3, N = 2, avg_length 2.5:
    #   idf = ln 2
    #   saturation = 2*2.2 / (2 + 1.2*(1 - 0.75 + 0.75*3/2.5))
    idf = math.log(2.0)
    saturation = 2.0 * (K1 + 1.0) / (2.0 + K1 * (1.0 - B + B * 3.0 / 2.5))
    assert hits[0].score == pytest.approx(idf * saturation)


def test_ties_break_by_passage_id_ascending(tmp_path: Path) -> None:
    index, _ = build(tmp_path, TWO_SOURCES)
    hits = search(index, "tea coffee")
    assert len(hits) == 2
    assert hits[0].score == pytest.approx(hits[1].score)
    assert hits[0].passage_id < hits[1].passage_id


def test_unseen_terms_return_no_hits(tmp_path: Path) -> None:
    index, _ = build(tmp_path, TWO_SOURCES)
    assert search(index, "zephyr quartz") == []


def test_blank_query_is_a_usage_error(tmp_path: Path) -> None:
    index, _ = build(tmp_path, TWO_SOURCES)
    with pytest.raises(UsageError, match="blank"):
        search(index, "   ")


@pytest.mark.parametrize("k", [0, -1, 101, 1_000])
def test_invalid_k_rejected(tmp_path: Path, k: int) -> None:
    index, _ = build(tmp_path, TWO_SOURCES)
    with pytest.raises(UsageError, match="k must be an integer"):
        search(index, "tea", k)


def test_valid_k_boundaries(tmp_path: Path) -> None:
    index, _ = build(tmp_path, TWO_SOURCES)
    assert len(search(index, "tea", 1)) == 1
    assert len(search(index, "tea coffee", 100)) == 2


def test_empty_corpus_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, [{"source_id": "s", "text": "     "}])
    loaded, digest = load_corpus(manifest_path)
    with pytest.raises(RetrievalError, match="no passages"):
        build_index(loaded, digest)


def test_index_reproducible_across_input_order(tmp_path: Path) -> None:
    forward, _ = build(tmp_path / "a", TWO_SOURCES)
    reverse, _ = build(tmp_path / "b", list(reversed(TWO_SOURCES)))
    assert forward.to_json() == reverse.to_json()


def test_index_round_trip_preserves_results(tmp_path: Path) -> None:
    index, index_path = build(tmp_path, TWO_SOURCES)
    reloaded = load_index(index_path)
    assert [h.passage_id for h in search(index, "tea coffee")] == [
        h.passage_id for h in search(reloaded, "tea coffee")
    ]


def test_index_write_is_atomic_and_deterministic(tmp_path: Path) -> None:
    _, index_path = build(tmp_path / "one", TWO_SOURCES)
    first_hash = _file_sha(index_path)
    _, again_path = build(tmp_path / "two", TWO_SOURCES)
    assert _file_sha(again_path) == first_hash
    # No temp files left behind next to the index.
    leftovers = [p.name for p in index_path.parent.iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_stale_manifest_rejected(tmp_path: Path) -> None:
    index, index_path = build(tmp_path, TWO_SOURCES)
    reloaded = load_index(index_path)
    manifest_path = tmp_path / "corpus" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest_before = _manifest_digest_of(manifest_path)
    reloaded.verify_manifest(digest_before)
    manifest["sources"][0]["title"] = "A changed title"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RetrievalError, match="stale index"):
        reloaded.verify_manifest(_manifest_digest_of(manifest_path))


def test_corrupt_index_rejected(tmp_path: Path) -> None:
    _, index_path = build(tmp_path, TWO_SOURCES)
    document = json.loads(index_path.read_text(encoding="utf-8"))
    document["passages"].pop(next(iter(document["passages"])))
    # Keep the index structurally loadable but empty of source links.
    index_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(RetrievalError, match="corrupt|passage"):
        load_index(index_path)


def test_wrong_index_version_rejected(tmp_path: Path) -> None:
    _, index_path = build(tmp_path, TWO_SOURCES)
    document = json.loads(index_path.read_text(encoding="utf-8"))
    document["index_version"] = "retrieval-index-999"
    index_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(RetrievalError, match="index_version"):
        load_index(index_path)


def test_tokenizer_casefolds_and_splits_word_runs() -> None:
    assert tokenize("Night-Sky TELESCOPE") == ["night", "sky", "telescope"]
    assert tokenize("Café naïve") == ["café", "naïve"]
    assert tokenize("2.7e1") == ["2", "7e1"]


def test_default_k_is_ten() -> None:
    assert DEFAULT_K == 10


def _file_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_digest_of(manifest_path: Path) -> str:
    from app.retrieval.corpus import manifest_digest

    return manifest_digest(read_manifest(manifest_path))
