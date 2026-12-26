"""Terminal extractive answers and span reopening.

Ask ranks passages and returns the top passage verbatim, labeled as an
unverified extract: lexical overlap does not imply support. Ask abstains
(with no text and no citations) when the query has zero matching terms or
no positive hit. Show reopens the exact cited span from the canonical
source text and verifies its digest, distinguishing corrupt artifacts from
abstention.

Retrieval output is kept separate from verified claims. Ask builds an
internal draft record and validates the retrieved passage fields against
the v1 bundle contract using the existing validation machinery, with empty
questions, claims and verdicts (a passage-only bundle).
"""

from __future__ import annotations

from typing import Any

from app.errors import BundleValidationError
from app.retrieval.corpus import sha256_text
from app.retrieval.errors import RetrievalError, UsageError
from app.retrieval.ranking import (
    DEFAULT_K,
    RANKER_VERSION,
    RetrievalIndex,
    search,
)
from app.validate import check

UNVERIFIED_NOTE = (
    "This extract has not been automatically checked. Lexical overlap does not imply support."
)


def passage_only_bundle(index: RetrievalIndex, passage_id: str, score: float) -> dict[str, Any]:
    """Build a v1 passage-only bundle (empty questions, claims, verdicts)."""
    passage = index.passages.get(passage_id)
    if passage is None:
        raise RetrievalError(f"unknown passage ID {passage_id!r}; it is not in the index")
    source = index.sources[passage["source_id"]]
    return {
        "schema_version": "1",
        "questions": [],
        "passages": [
            {
                "id": passage["passage_id"],
                "snapshot_id": passage["snapshot_id"],
                "source_id": passage["source_id"],
                "source_url": source["source_url"],
                "source_text": source["source_text"],
                "start": passage["start"],
                "end": passage["end"],
                "text": passage["text"],
                "retrieval_score": score,
                "retriever_version": RANKER_VERSION,
            }
        ],
        "claims": [],
        "verdicts": [],
    }


def ask(index: RetrievalIndex, question: str, k: int = DEFAULT_K) -> dict[str, Any]:
    """Answer a question extractively or abstain; return the draft record."""
    if not question.strip():
        raise UsageError("question must not be blank")
    hits = search(index, question, k)
    if not hits:
        return {
            "question": question,
            "status": "abstained",
            "mode": "extractive",
            "answer": None,
            "citations": [],
            "ranker_version": RANKER_VERSION,
            "note": UNVERIFIED_NOTE,
        }
    top = hits[0]
    # The retrieved passage must satisfy the shared v1 contract before it
    # can be returned as a draft answer.
    bundle = passage_only_bundle(index, top.passage_id, top.score)
    try:
        check(bundle)
    except BundleValidationError as error:
        raise RetrievalError(
            f"retrieved passage fails the v1 bundle contract ({error.code} at {error.path}); "
            "the index or corpus is inconsistent; rebuild the index"
        ) from None
    return {
        "question": question,
        "status": "answered",
        "mode": "extractive",
        "answer": top.text,
        "answer_sha256": sha256_text(top.text),
        "citations": [
            {
                "passage_id": top.passage_id,
                "source_url": top.source_url,
                "start": top.start,
                "end": top.end,
                "retrieval_score": top.score,
            }
        ],
        "ranker_version": RANKER_VERSION,
        "note": UNVERIFIED_NOTE,
    }


def show(index: RetrievalIndex, passage_id: str) -> dict[str, Any]:
    """Reopen the exact span for a passage and verify its digest."""
    passage = index.passages.get(passage_id)
    if passage is None:
        raise RetrievalError(
            f"unknown passage ID {passage_id!r}; it is not in the index; "
            "check the ID or rebuild the index"
        )
    source = index.sources.get(passage["source_id"])
    if source is None:
        raise RetrievalError(
            f"index is corrupt: passage {passage_id!r} references missing source "
            f"{passage['source_id']!r}; rebuild the index"
        )
    source_text = source["source_text"]
    start = passage["start"]
    end = passage["end"]
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end:
        raise RetrievalError(
            f"index is corrupt: passage {passage_id!r} has invalid offsets; rebuild the index"
        )
    if end > len(source_text):
        raise RetrievalError(
            f"index is corrupt: passage {passage_id!r} end offset exceeds the canonical "
            "source text; the source text changed after indexing; re-pin the manifest "
            "and rebuild the index"
        )
    span = source_text[start:end]
    digest = sha256_text(span)
    recorded = passage.get("text_sha256")
    if not isinstance(recorded, str) or digest != recorded or span != passage["text"]:
        raise RetrievalError(
            f"index is corrupt: passage {passage_id!r} digest drift; the reopened span does "
            "not match the recorded digest; rebuild the index from the pinned corpus"
        )
    return {
        "passage_id": passage_id,
        "source_id": passage["source_id"],
        "snapshot_id": passage["snapshot_id"],
        "source_url": source["source_url"],
        "start": start,
        "end": end,
        "text": span,
        "text_sha256": digest,
        "digest_verified": True,
    }
