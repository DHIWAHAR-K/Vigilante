"""Draft retrieval transport records for the Phase 03 viewer.

The transport is deliberately a thin mapping over the Phase 02 answer
functions. ``ask`` keeps its existing CLI semantics; this module only shapes a
draft answer for the HTTP stream and resolves the cited span through ``show``.
It never invents a verdict, verifies support or promotes a lower-ranked hit.

The evidence record likewise reopens one cited passage through ``show`` and
adds bounded context from the canonical source. It never returns a source
object, a filesystem path or a whole article.
"""

from __future__ import annotations

from typing import Any

from app.retrieval.answer import ask, show
from app.retrieval.corpus import parse_passage_id, sha256_text
from app.retrieval.errors import RetrievalError
from app.retrieval.ranking import RetrievalIndex

CONTEXT_CODE_POINTS = 200


def build_ask_result(index: RetrievalIndex, question: str) -> dict[str, Any]:
    """Shape one draft answer and verify its single cited span."""
    draft = ask(index, question)
    if draft["status"] == "abstained":
        return {
            "status": "abstained",
            "mode": draft["mode"],
            "answer": None,
            "citations": [],
            "ranker_version": draft["ranker_version"],
            "note": draft["note"],
        }

    answer = draft["answer"]
    answer_sha256 = draft["answer_sha256"]
    citations = draft["citations"]
    if not isinstance(answer, str) or not isinstance(answer_sha256, str) or not citations:
        raise RetrievalError("answer record is inconsistent; rebuild the index")
    citation = citations[0]
    passage_id = citation["passage_id"]
    record = show(index, passage_id)
    if (
        record["text"] != answer
        or record["text_sha256"] != answer_sha256
        or record["start"] != citation["start"]
        or record["end"] != citation["end"]
        or record["source_url"] != citation["source_url"]
    ):
        raise RetrievalError("cited span verification failed; rebuild the index")
    source = index.sources[record["source_id"]]
    return {
        "status": "answered",
        "mode": draft["mode"],
        "answer": answer,
        "answer_sha256": answer_sha256,
        "citations": [
            {
                "passage_id": passage_id,
                "title": source["title"],
                "source_url": record["source_url"],
                "start": record["start"],
                "end": record["end"],
                "score": citation["retrieval_score"],
            }
        ],
        "ranker_version": draft["ranker_version"],
        "note": draft["note"],
    }


def build_evidence(index: RetrievalIndex, passage_id: str) -> dict[str, Any]:
    """Reopen one passage and return exact text with bounded context."""
    snapshot_id, source_id, start, end = parse_passage_id(passage_id)
    record = show(index, passage_id)
    if (
        record["snapshot_id"] != snapshot_id
        or record["source_id"] != source_id
        or record["start"] != start
        or record["end"] != end
    ):
        raise RetrievalError("evidence identity mismatch; rebuild the index")
    source = index.sources[record["source_id"]]
    source_text = source["source_text"]
    text = record["text"]
    if not isinstance(text, str) or sha256_text(text) != record["text_sha256"]:
        raise RetrievalError("evidence digest mismatch; rebuild the index")
    before = source_text[max(0, start - CONTEXT_CODE_POINTS) : start]
    after = source_text[end : end + CONTEXT_CODE_POINTS]
    return {
        "passage_id": passage_id,
        "snapshot_id": record["snapshot_id"],
        "source_id": record["source_id"],
        "title": source["title"],
        "source_url": record["source_url"],
        "start": start,
        "end": end,
        "text": text,
        "text_sha256": record["text_sha256"],
        "before": before,
        "after": after,
    }
