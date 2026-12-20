"""Corpus manifest, snapshot identity and chunking tests."""

from __future__ import annotations

import json
from pathlib import Path

import corpuskit
import pytest

from app.retrieval.corpus import (
    CHUNKER_VERSION,
    OVERLAP_CODE_POINTS,
    STRIDE_CODE_POINTS,
    WINDOW_CODE_POINTS,
    CorpusError,
    chunk_source,
    derive_snapshot_id,
    load_corpus,
    manifest_digest,
    read_manifest,
)

SIMPLE = [{"source_id": "s-one", "text": "starlight tea teapot comet"}]


def test_short_article_single_window() -> None:
    text = "a" * 100
    spans = chunk_source(text)
    assert [(s.start, s.end) for s in spans] == [(0, 100)]


def _marker_text(length: int) -> str:
    """Non-periodic filler so chunk windows never collide by exact text."""
    return " ".join(f"w{i:06d}" for i in range(length // 8 + 1))[:length]


def test_window_boundaries() -> None:
    exact = chunk_source(_marker_text(WINDOW_CODE_POINTS))
    assert [(s.start, s.end) for s in exact] == [(0, WINDOW_CODE_POINTS)]
    one_over = chunk_source(_marker_text(WINDOW_CODE_POINTS + 1))
    assert [(s.start, s.end) for s in one_over] == [
        (0, WINDOW_CODE_POINTS),
        (STRIDE_CODE_POINTS, WINDOW_CODE_POINTS + 1),
    ]
    # 800 + 680 = 1480: the second window reaches the end exactly.
    two_windows = chunk_source(_marker_text(WINDOW_CODE_POINTS + STRIDE_CODE_POINTS))
    assert [(s.start, s.end) for s in two_windows] == [
        (0, WINDOW_CODE_POINTS),
        (STRIDE_CODE_POINTS, WINDOW_CODE_POINTS + STRIDE_CODE_POINTS),
    ]
    three_windows = chunk_source(_marker_text(WINDOW_CODE_POINTS + STRIDE_CODE_POINTS + 1))
    assert len(three_windows) == 3
    assert three_windows[-1].end == WINDOW_CODE_POINTS + STRIDE_CODE_POINTS + 1


def test_overlap_is_recorded_between_neighbours() -> None:
    text = _marker_text(WINDOW_CODE_POINTS + STRIDE_CODE_POINTS + 200)
    spans = chunk_source(text)
    assert len(spans) == 3
    assert spans[1].start == spans[0].end - OVERLAP_CODE_POINTS
    assert spans[2].start == spans[1].end - OVERLAP_CODE_POINTS


def test_non_bmp_offsets_count_code_points() -> None:
    # Each emoji below is one non-BMP code point (two UTF-16 units).
    text = "🔭" * 900 + " comet"
    spans = chunk_source(text)
    assert all(span.text == text[span.start : span.end] for span in spans)
    assert spans[-1].end == len(text)
    for span in spans:
        # Slicing by code point offsets must reproduce the exact window.
        assert span.text.count("🔭") == span.end - span.start or span.text.endswith("comet")


def test_repeated_text_deduplicates_to_earliest_span() -> None:
    # Period 10 divides the stride 680 and 5560 is a multiple of the stride
    # plus the window, so every window has identical text of identical length.
    text = "starlight " * 556
    spans = chunk_source(text)
    assert [(s.start, s.end) for s in spans] == [(0, WINDOW_CODE_POINTS)]


def test_whitespace_only_windows_are_skipped() -> None:
    text = "alpha" + " " * 1500 + "omega"
    spans = chunk_source(text)
    assert [(s.start, s.end) for s in spans] == [(0, 800), (1360, len(text))]


def test_manifest_loads_and_pins_texts(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SIMPLE)
    sources, digest = load_corpus(manifest_path)
    assert len(sources) == 1
    assert sources[0].source_text == "starlight tea teapot comet"
    assert len(digest) == 64


def test_snapshot_id_excludes_timestamps_and_paths(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SIMPLE)
    manifest = read_manifest(manifest_path)
    base = derive_snapshot_id(manifest["sources"][0], "retrieval-corpus-1")
    changed_time = dict(manifest["sources"][0])
    changed_time["acquired_at"] = "2030-01-01T00:00:00Z"
    assert derive_snapshot_id(changed_time, "retrieval-corpus-1") == base
    changed_title = dict(manifest["sources"][0])
    changed_title["title"] = "A different title"
    assert derive_snapshot_id(changed_title, "retrieval-corpus-1") != base


def test_duplicate_source_ids_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SIMPLE)
    manifest = read_json_or_manifest(manifest_path)
    manifest["sources"].append(dict(manifest["sources"][0]))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CorpusError, match="duplicate source_id"):
        load_corpus(manifest_path)


def read_json_or_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_missing_required_field_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SIMPLE)
    manifest = read_json_or_manifest(manifest_path)
    del manifest["sources"][0]["title"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CorpusError, match="missing required field 'title'"):
        load_corpus(manifest_path)


def test_empty_text_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, [{"source_id": "s", "text": ""}])
    with pytest.raises(CorpusError, match="empty extracted text"):
        load_corpus(manifest_path)


def test_invalid_encoding_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SIMPLE)
    (tmp_path / "s-one.txt").write_bytes(b"ok \xff\xfe broken")
    with pytest.raises(CorpusError, match="not valid UTF-8"):
        load_corpus(manifest_path)


def test_digest_drift_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SIMPLE)
    (tmp_path / "s-one.txt").write_text("tampered content", encoding="utf-8")
    with pytest.raises(CorpusError, match="digest drift"):
        load_corpus(manifest_path)


def test_colon_in_source_id_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, [{"source_id": "bad:id", "text": "x"}])
    with pytest.raises(CorpusError, match="colon"):
        load_corpus(manifest_path)


def test_wrong_chunker_version_rejected(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(
        tmp_path, [{"source_id": "s", "text": "x", "chunker_version": "other-1"}]
    )
    with pytest.raises(CorpusError, match="chunked with"):
        load_corpus(manifest_path)


def test_empty_sources_rejected(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"manifest_version": "retrieval-corpus-1", "sources": []}), encoding="utf-8"
    )
    with pytest.raises(CorpusError, match="at least one source"):
        load_corpus(manifest_path)


def test_manifest_digest_changes_with_content(tmp_path: Path) -> None:
    manifest_path = corpuskit.write_corpus(tmp_path, SIMPLE)
    before = manifest_digest(read_manifest(manifest_path))
    manifest = read_json_or_manifest(manifest_path)
    manifest["sources"][0]["title"] = "Another title"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert manifest_digest(read_manifest(manifest_path)) != before


def test_chunker_version_constant() -> None:
    assert CHUNKER_VERSION == "fixed-800-overlap-120-1"
    assert WINDOW_CODE_POINTS - OVERLAP_CODE_POINTS == STRIDE_CODE_POINTS
