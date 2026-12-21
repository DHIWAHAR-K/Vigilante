"""Corpus manifest handling, snapshot identity and deterministic chunking.

Phase 02 of Vigilante turns pinned source material into a reproducible
passage corpus. Every source is described by a manifest record. For real
third-party material only the manifest, original judgments and preparation
instructions are committed; raw and extracted files stay outside Git. For
synthetic fixtures the project authors the text, so both the manifest and
the extracted files are committed.

Identity rules:

- The canonical ``source_text`` is the exact pinned extracted UTF-8 text.
  It is never normalized after extraction.
- ``snapshot_id`` is derived from the sorted stable manifest fields,
  excluding timestamps (``acquired_at``), local layout (paths) and the ID
  itself, so it changes only when pinned content or provenance changes.
- Passage IDs are ``snapshot_id:source_id:start:end`` with colon-free
  snapshot and source IDs and zero-based half-open code point offsets.

Chunking rules:

- Windows of 800 code points with 120 code points of overlap (stride 680).
- The first window that reaches the end of the text is the last one.
- Whitespace-only windows are skipped.
- Windows with exactly equal text within one source are deduplicated,
  keeping the earliest occurrence. Distinct sources are always preserved.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.retrieval.errors import CorpusError

MANIFEST_VERSION = "retrieval-corpus-1"
CHUNKER_VERSION = "fixed-800-overlap-120-1"
WINDOW_CODE_POINTS = 800
OVERLAP_CODE_POINTS = 120
STRIDE_CODE_POINTS = WINDOW_CODE_POINTS - OVERLAP_CODE_POINTS

REQUIRED_FIELDS = (
    "source_id",
    "title",
    "revision",
    "source_url",
    "acquisition_method",
    "acquired_at",
    "attribution",
    "license_url",
    "redistribution",
    "raw_sha256",
    "extracted_sha256",
    "extractor_version",
    "chunker_version",
    "extracted_path",
)
OPTIONAL_FIELDS = ("raw_path", "notes")
# Fields that define snapshot identity. Timestamps, local paths, notes and
# the derived ID itself are deliberately excluded.
STABLE_FIELDS = (
    "source_id",
    "title",
    "revision",
    "source_url",
    "acquisition_method",
    "attribution",
    "license_url",
    "redistribution",
    "raw_sha256",
    "extracted_sha256",
    "extractor_version",
    "chunker_version",
)
REDISTRIBUTION_VALUES = ("permitted", "restricted", "prohibited")


@dataclass(frozen=True)
class ChunkSpan:
    """A zero-based half-open code point span of extracted text."""

    start: int
    end: int
    text: str


@dataclass(frozen=True)
class CorpusSource:
    """One validated manifest record together with its extracted text."""

    source_id: str
    title: str
    revision: str
    source_url: str
    raw_sha256: str
    extracted_sha256: str
    extractor_version: str
    chunker_version: str
    redistribution: str
    snapshot_id: str
    source_text: str


def sha256_text(text: str) -> str:
    """SHA-256 of the exact UTF-8 bytes of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    """Deterministic JSON serialization with sorted keys."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def manifest_digest(manifest: dict[str, Any]) -> str:
    """Digest over the whole manifest document, used for staleness checks.

    Source records are sorted canonically first, so reordering the sources
    list does not change the digest while any content change does.
    """
    payload = dict(manifest)
    sources = payload.get("sources")
    if isinstance(sources, list):
        payload["sources"] = sorted(sources, key=canonical_json)
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def derive_snapshot_id(record: dict[str, Any], manifest_version: str) -> str:
    """Derive the snapshot ID from the stable manifest fields of one source."""
    payload: dict[str, Any] = {field: record[field] for field in STABLE_FIELDS}
    payload["manifest_version"] = manifest_version
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def chunk_source(source_text: str) -> list[ChunkSpan]:
    """Split extracted text into deterministic overlapping windows."""
    spans: list[ChunkSpan] = []
    seen_texts: set[str] = set()
    total = len(source_text)
    start = 0
    while True:
        end = min(start + WINDOW_CODE_POINTS, total)
        window = source_text[start:end]
        if not window.isspace() and window not in seen_texts:
            # Exact-span deduplication: identical window text within one
            # source keeps only the earliest provenance.
            seen_texts.add(window)
            spans.append(ChunkSpan(start=start, end=end, text=window))
        if end >= total:
            # The first window reaching the end is the last one.
            break
        start += STRIDE_CODE_POINTS
    return spans


def read_manifest(path: Path) -> dict[str, Any]:
    """Read and structurally validate a corpus manifest document."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise CorpusError(f"cannot read manifest {path}: {error}") from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise CorpusError(f"manifest {path} is not valid UTF-8") from None
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as error:
        raise CorpusError(f"manifest {path} is not valid JSON: {error}") from None
    if not isinstance(manifest, dict):
        raise CorpusError(f"manifest {path} must be a JSON object")
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise CorpusError(
            f"manifest {path} has unsupported manifest_version "
            f"{manifest.get('manifest_version')!r}; expected {MANIFEST_VERSION!r}"
        )
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise CorpusError(f"manifest {path} must list at least one source")
    return manifest


def load_corpus(manifest_path: Path) -> tuple[list[CorpusSource], str]:
    """Load and validate a corpus manifest and its extracted texts.

    Returns the validated sources in manifest order and the manifest digest.
    """
    manifest = read_manifest(manifest_path)
    corpus_dir = manifest_path.parent
    seen_ids: set[str] = set()
    sources: list[CorpusSource] = []
    for position, record in enumerate(manifest["sources"]):
        if not isinstance(record, dict):
            raise CorpusError(f"manifest source #{position} must be an object")
        sources.append(_load_source(record, corpus_dir, position))
        source_id = sources[-1].source_id
        if source_id in seen_ids:
            raise CorpusError(f"duplicate source_id {source_id!r} in {manifest_path}")
        seen_ids.add(source_id)
    return sources, manifest_digest(manifest)


def _load_source(record: dict[str, Any], corpus_dir: Path, position: int) -> CorpusSource:
    where = f"manifest source #{position}"
    for field in REQUIRED_FIELDS:
        if field not in record:
            raise CorpusError(f"{where} is missing required field {field!r}")
    unknown = set(record) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS)
    if unknown:
        raise CorpusError(f"{where} has unknown fields: {sorted(unknown)}")

    source_id = record["source_id"]
    if not isinstance(source_id, str) or not source_id:
        raise CorpusError(f"{where} has an invalid source_id")
    if ":" in source_id:
        raise CorpusError(
            f"{where} source_id {source_id!r} contains a colon; passage IDs would be ambiguous"
        )
    for field in ("title", "revision", "source_url", "acquisition_method", "acquired_at"):
        if not isinstance(record[field], str) or not record[field]:
            raise CorpusError(f"{where} has an invalid {field!r}")
    if not isinstance(record["attribution"], str):
        raise CorpusError(f"{where} has an invalid 'attribution'")
    if not isinstance(record["license_url"], str) and record["license_url"] is not None:
        raise CorpusError(f"{where} has an invalid 'license_url'")
    if record["redistribution"] not in REDISTRIBUTION_VALUES:
        raise CorpusError(
            f"{where} has an invalid 'redistribution'; expected one of {REDISTRIBUTION_VALUES}"
        )
    for field in ("raw_sha256", "extracted_sha256", "extractor_version", "chunker_version"):
        value = record[field]
        if not isinstance(value, str) or not value:
            raise CorpusError(f"{where} has an invalid {field!r}")
    if record["chunker_version"] != CHUNKER_VERSION:
        raise CorpusError(
            f"{where} was chunked with {record['chunker_version']!r}; this runtime implements "
            f"{CHUNKER_VERSION!r}"
        )
    if not isinstance(record["extracted_path"], str) or not record["extracted_path"]:
        raise CorpusError(f"{where} has an invalid 'extracted_path'")

    source_text = _read_extracted(corpus_dir / record["extracted_path"], record, where)
    if record.get("raw_path") is not None:
        _verify_raw_file(corpus_dir / str(record["raw_path"]), record, where)
    elif record["raw_sha256"] != record["extracted_sha256"]:
        raise CorpusError(
            f"{where} has no raw_path but raw_sha256 differs from extracted_sha256; "
            "synthetic sources must record the same digest for raw and extracted text"
        )
    if not source_text:
        raise CorpusError(f"{where} has empty extracted text")
    if sha256_text(source_text) != record["extracted_sha256"]:
        raise CorpusError(
            f"{where} extracted text digest drift: manifest pins "
            f"{record['extracted_sha256']} but the file hashes differently; "
            "re-pin the manifest or restore the pinned text"
        )

    return CorpusSource(
        source_id=source_id,
        title=record["title"],
        revision=record["revision"],
        source_url=record["source_url"],
        raw_sha256=record["raw_sha256"],
        extracted_sha256=record["extracted_sha256"],
        extractor_version=record["extractor_version"],
        chunker_version=record["chunker_version"],
        redistribution=record["redistribution"],
        snapshot_id=derive_snapshot_id(record, MANIFEST_VERSION),
        source_text=source_text,
    )


def _read_extracted(path: Path, record: dict[str, Any], where: str) -> str:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise CorpusError(f"{where}: cannot read extracted text {path}: {error}") from None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise CorpusError(f"{where}: extracted text {path} is not valid UTF-8") from None


def _verify_raw_file(path: Path, record: dict[str, Any], where: str) -> None:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise CorpusError(f"{where}: cannot read raw file {path}: {error}") from None
    digest = hashlib.sha256(raw).hexdigest()
    if digest != record["raw_sha256"]:
        raise CorpusError(
            f"{where} raw file digest drift: manifest pins {record['raw_sha256']} "
            f"but {path} hashes to {digest}"
        )


def passage_id(snapshot_id: str, source_id: str, start: int, end: int) -> str:
    """Canonical passage ID with colon-free components."""
    if ":" in snapshot_id or ":" in source_id:
        raise CorpusError("passage ID components must not contain colons")
    return f"{snapshot_id}:{source_id}:{start}:{end}"


PASSAGE_ID_RE = re.compile(r"^[0-9a-f]{64}:[^:]+:[0-9]+:[0-9]+$")


def parse_passage_id(value: str) -> tuple[str, str, int, int]:
    """Split a canonical passage ID into its components."""
    match = PASSAGE_ID_RE.match(value)
    if match is None:
        raise CorpusError(f"malformed passage ID {value!r}")
    snapshot_id, source_id, start_text, end_text = value.split(":")
    return snapshot_id, source_id, int(start_text), int(end_text)
