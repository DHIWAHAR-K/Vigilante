"""Request parsing and event records for ``POST /v1/conversation/turn``.

Milestone 4 transport, milestone 6 golden events. The stream is NDJSON:

- ``started`` carries the request, session, turn, corpus, model and policy
  identities. A display needs all of them before showing anything.
- ``progress`` events carry metadata only: the stage and counts. No draft
  text ever appears before every check has finished.
- ``result`` is one atomic terminal event with only approved claims,
  numbered citations and withheld counts, or a safe abstention or
  clarification request.
- ``error`` is the other terminal event; it never echoes claim or question
  text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.conversation import TRANSPORT_SCHEMA_VERSION, ConversationError

MAX_QUESTION_CODE_POINTS = 500
MAX_BODY_FIELDS = {"schema_version", "session_id", "reset", "question"}


@dataclass(frozen=True)
class TurnRequest:
    """One validated conversation turn request."""

    question: str
    session_id: str | None
    reset: bool


def parse_request(body: bytes) -> TurnRequest:
    """Parse and validate one turn request body."""
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise ConversationError("body is not UTF-8 JSON") from None
    if not isinstance(payload, dict):
        raise ConversationError("body must be an object")
    if not set(payload) <= MAX_BODY_FIELDS or "question" not in payload:
        raise ConversationError("unexpected request fields")
    if payload.get("schema_version") != TRANSPORT_SCHEMA_VERSION:
        raise ConversationError("unsupported request version")
    question = payload["question"]
    if not isinstance(question, str):
        raise ConversationError("question must be a string")
    trimmed = question.strip()
    if not 1 <= len(trimmed) <= MAX_QUESTION_CODE_POINTS:
        raise ConversationError(
            f"question must be 1-{MAX_QUESTION_CODE_POINTS} code points after trimming"
        )
    if any(0xD800 <= ord(character) <= 0xDFFF for character in trimmed):
        raise ConversationError("question contains surrogates")
    session_id = payload.get("session_id")
    if session_id is not None and (
        not isinstance(session_id, str) or not 1 <= len(session_id) <= 64
    ):
        raise ConversationError("session_id must be an opaque string of 1-64 characters")
    reset = payload.get("reset", False)
    if not isinstance(reset, bool):
        raise ConversationError("reset must be a boolean")
    if reset and session_id is None:
        raise ConversationError("reset needs the session being reset")
    return TurnRequest(trimmed, session_id, reset)


def started_event(
    *,
    request_id: str,
    session_id: str,
    turn_id: str,
    corpus: dict[str, Any],
    model: dict[str, Any],
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "session_id": session_id,
        "turn_id": turn_id,
        "seq": 0,
        "type": "started",
        "corpus": corpus,
        "model": model,
    }


def progress_event(
    *, request_id: str, session_id: str, turn_id: str, seq: int, stage: str, detail: dict[str, Any]
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "session_id": session_id,
        "turn_id": turn_id,
        "seq": seq,
        "type": "progress",
        "stage": stage,
        "detail": detail,
    }


def result_event(
    *, request_id: str, session_id: str, turn_id: str, seq: int, result: dict[str, Any]
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "session_id": session_id,
        "turn_id": turn_id,
        "seq": seq,
        "type": "result",
        "result": result,
    }


def error_event(
    *, request_id: str, session_id: str, turn_id: str, seq: int, code: str, message: str
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "session_id": session_id,
        "turn_id": turn_id,
        "seq": seq,
        "type": "error",
        "error": {"code": code, "message": message},
    }


def abstain_result(reason: str, draft_claim_count: int, withheld: dict[str, int]) -> dict[str, Any]:
    return {
        "status": "abstained",
        "reason": reason,
        "answer_claims": [],
        "citations": [],
        "draft_claim_count": draft_claim_count,
        "withheld_counts": withheld,
    }


def clarification_result(message: str) -> dict[str, Any]:
    return {
        "status": "clarification_requested",
        "message": message,
        "answer_claims": [],
        "citations": [],
        "draft_claim_count": 0,
        "withheld_counts": {},
    }


def answered_result(
    claims: list[dict[str, Any]], citations: list[dict[str, Any]], withheld: dict[str, int]
) -> dict[str, Any]:
    return {
        "status": "answered",
        "answer_claims": claims,
        "citations": citations,
        "draft_claim_count": len(claims) + sum(withheld.values()),
        "withheld_counts": withheld,
    }


__all__ = [
    "TurnRequest",
    "abstain_result",
    "answered_result",
    "clarification_result",
    "error_event",
    "parse_request",
    "progress_event",
    "result_event",
    "started_event",
]
