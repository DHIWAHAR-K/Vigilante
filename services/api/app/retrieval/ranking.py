"""Deterministic lexical ranking: tokenization, BM25 and the JSON index.

The index is a small in-memory postings structure serialized as sorted JSON
so ranking stays inspectable and byte-reproducible. It contains no
timestamps: building twice from the same corpus produces an identical file.

Ranking contract:

- Query and passage text are tokenized identically as Unicode word runs,
  casefolded for scoring only; display text is never modified.
- Scoring uses unique query terms and BM25 with k1=1.2, b=0.75 and
  idf = ln(1 + (N - df + 0.5) / (df + 0.5)).
- Results are sorted by positive finite score descending, then passage ID
  ascending. k defaults to 10 and must be an integer in 1..100.
- Empty indexes and malformed options are rejected.
- The index records the corpus manifest digest; loaders reject stale
  manifest versions.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.retrieval.corpus import (
    CorpusSource,
    chunk_source,
    passage_id,
    sha256_text,
)
from app.retrieval.errors import RetrievalError, UsageError

INDEX_VERSION = "retrieval-index-1"
TOKENIZER_VERSION = "unicode-wordrun-casefold-1"
RANKER_VERSION = "bm25-k1.2-b0.75-1"
K1 = 1.2
B = 0.75
DEFAULT_K = 10
MIN_K = 1
MAX_K = 100

_WORD_RUN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize as Unicode word runs, casefolded for scoring only."""
    return [match.group(0).casefold() for match in _WORD_RUN_RE.finditer(text)]


@dataclass(frozen=True)
class Hit:
    """One ranked passage with everything needed to cite it."""

    passage_id: str
    score: float
    source_id: str
    snapshot_id: str
    source_url: str
    start: int
    end: int
    text: str


class RetrievalIndex:
    """In-memory postings index over chunked corpus passages."""

    def __init__(
        self,
        manifest_digest: str,
        sources: dict[str, dict[str, str]],
        passages: dict[str, dict[str, Any]],
        postings: dict[str, dict[str, int]],
    ) -> None:
        self.manifest_digest = manifest_digest
        self.sources = sources
        self.passages = passages
        self.postings = postings
        lengths: dict[str, int] = {pid: 0 for pid in passages}
        for entries in postings.values():
            for pid, tf in entries.items():
                lengths[pid] += tf
        self.doc_lengths = lengths
        self.n_passages = len(passages)
        self.avg_length = sum(lengths.values()) / len(lengths) if lengths else 0.0

    @property
    def passage_ids_sorted(self) -> list[str]:
        return sorted(self.passages)

    def to_json(self) -> str:
        """Serialize as sorted, indented JSON for byte reproducibility."""
        return (
            json.dumps(
                {
                    "index_version": INDEX_VERSION,
                    "manifest_digest": self.manifest_digest,
                    "tokenizer_version": TOKENIZER_VERSION,
                    "ranker_version": RANKER_VERSION,
                    "sources": self.sources,
                    "passages": self.passages,
                    "postings": self.postings,
                },
                sort_keys=True,
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )

    def write(self, path: Path) -> None:
        """Write the index atomically: temp file in the same directory, then rename."""
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        )
        try:
            with handle:
                handle.write(self.to_json())
            os.replace(handle.name, path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise

    def verify_manifest(self, digest: str) -> None:
        """Reject stale manifest versions recorded at build time."""
        if self.manifest_digest != digest:
            raise RetrievalError(
                "stale index: it was built from a different manifest version; "
                "rebuild the index with the current manifest"
            )


def build_index(sources: list[CorpusSource], manifest_digest: str) -> RetrievalIndex:
    """Build an index from validated corpus sources."""
    source_records: dict[str, dict[str, str]] = {}
    passages: dict[str, dict[str, Any]] = {}
    postings: dict[str, dict[str, int]] = {}
    for source in sorted(sources, key=lambda item: item.source_id):
        source_records[source.source_id] = {
            "snapshot_id": source.snapshot_id,
            "title": source.title,
            "revision": source.revision,
            "source_url": source.source_url,
            "source_text": source.source_text,
            "extractor_version": source.extractor_version,
            "chunker_version": source.chunker_version,
        }
        for span in chunk_source(source.source_text):
            pid = passage_id(source.snapshot_id, source.source_id, span.start, span.end)
            if pid in passages:
                raise RetrievalError(f"passage ID collision for {pid}")
            passages[pid] = {
                "passage_id": pid,
                "source_id": source.source_id,
                "snapshot_id": source.snapshot_id,
                "start": span.start,
                "end": span.end,
                "text": span.text,
                "text_sha256": sha256_text(span.text),
            }
            for token in tokenize(span.text):
                postings.setdefault(token, {})
                postings[token][pid] = postings[token].get(pid, 0) + 1
    if not passages:
        raise RetrievalError("corpus produced no passages; refusing to build an empty index")
    return RetrievalIndex(
        manifest_digest=manifest_digest,
        sources=source_records,
        passages=passages,
        postings=postings,
    )


def load_index(path: Path) -> RetrievalIndex:
    """Load an index file, validating its structure and versions."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise RetrievalError(f"cannot read index {path}: {error}") from None
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RetrievalError(f"index {path} is corrupt: {error}") from None
    if not isinstance(document, dict):
        raise RetrievalError(f"index {path} is corrupt: expected a JSON object")
    if document.get("index_version") != INDEX_VERSION:
        raise RetrievalError(
            f"index {path} has unsupported index_version "
            f"{document.get('index_version')!r}; expected {INDEX_VERSION!r}"
        )
    for key in ("manifest_digest", "tokenizer_version", "ranker_version"):
        if not isinstance(document.get(key), str) or not document[key]:
            raise RetrievalError(f"index {path} is corrupt: missing {key!r}")
    if document["tokenizer_version"] != TOKENIZER_VERSION:
        raise RetrievalError(
            f"index {path} was tokenized with {document['tokenizer_version']!r}; "
            f"this runtime implements {TOKENIZER_VERSION!r}"
        )
    if document["ranker_version"] != RANKER_VERSION:
        raise RetrievalError(
            f"index {path} was ranked with {document['ranker_version']!r}; "
            f"this runtime implements {RANKER_VERSION!r}"
        )
    sources = document.get("sources")
    passages = document.get("passages")
    postings = document.get("postings")
    for name, value in (("sources", sources), ("passages", passages), ("postings", postings)):
        if not isinstance(value, dict):
            raise RetrievalError(f"index {path} is corrupt: {name!r} must be an object")
    assert isinstance(sources, dict)
    assert isinstance(passages, dict)
    assert isinstance(postings, dict)
    for pid, passage in passages.items():
        if not isinstance(passage, dict) or passage.get("passage_id") != pid:
            raise RetrievalError(f"index {path} is corrupt: passage {pid!r} is malformed")
        if passage.get("source_id") not in sources:
            raise RetrievalError(
                f"index {path} is corrupt: passage {pid!r} references a missing source"
            )
    for term, entries in postings.items():
        if not isinstance(entries, dict):
            raise RetrievalError(f"index {path} is corrupt: postings for {term!r}")
        for pid in entries:
            if pid not in passages:
                raise RetrievalError(
                    f"index {path} is corrupt: postings reference unknown passage {pid!r}"
                )
    index = RetrievalIndex(
        manifest_digest=document["manifest_digest"],
        sources=sources,
        passages=passages,
        postings=postings,
    )
    if not index.passages:
        raise RetrievalError(f"index {path} contains no passages; refusing to search it")
    return index


def search(index: RetrievalIndex, query: str, k: int = DEFAULT_K) -> list[Hit]:
    """Rank passages for a query with BM25 over unique query terms."""
    if not isinstance(k, int) or isinstance(k, bool) or not MIN_K <= k <= MAX_K:
        raise UsageError(f"k must be an integer in {MIN_K}..{MAX_K}; got {k!r}")
    if not query.strip():
        raise UsageError("query must not be blank")
    if not index.passages:
        raise RetrievalError("index contains no passages; refusing to search it")

    query_terms = sorted(set(tokenize(query)))
    scores: dict[str, float] = {}
    for term in query_terms:
        entries = index.postings.get(term)
        if not entries:
            continue
        df = len(entries)
        idf = math.log(1.0 + (index.n_passages - df + 0.5) / (df + 0.5))
        for pid, tf in entries.items():
            length = index.doc_lengths[pid]
            saturation = tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * length / index.avg_length))
            scores[pid] = scores.get(pid, 0.0) + idf * saturation

    ranked = sorted(
        (pid for pid, score in scores.items() if score > 0.0 and math.isfinite(score)),
        key=lambda pid: (-scores[pid], pid),
    )
    hits: list[Hit] = []
    for pid in ranked[:k]:
        passage = index.passages[pid]
        source = index.sources[passage["source_id"]]
        hits.append(
            Hit(
                passage_id=pid,
                score=scores[pid],
                source_id=passage["source_id"],
                snapshot_id=passage["snapshot_id"],
                source_url=source["source_url"],
                start=passage["start"],
                end=passage["end"],
                text=passage["text"],
            )
        )
    return hits
