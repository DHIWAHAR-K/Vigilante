"""Vigilante API surface through Phase 03.

Endpoints:
- GET  /health       -> 200 {"status": "ok"}
- POST /v1/validate  -> 200 with the unchanged bundle, or 422 with error code and path
- POST /v1/ask       -> draft retrieval transport as UTF-8 NDJSON
- GET  /v1/evidence  -> one verified passage span with bounded context
- POST /v1/verify    -> claim checks against cited passages (disabled by default)
- POST /v1/conversation/turn -> conversational answer stream (disabled by default)

Interactive docs are disabled because they load remote assets. Retrieval is
configured explicitly from the environment and loaded once per process; a
missing or stale index never stops ``/health`` or ``/v1/validate`` from working.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.conversation import ConversationError
from app.conversation.service import (
    E_CONVERSATION_REQUEST,
    E_CONVERSATION_UNAVAILABLE,
    conversation_runtime_from_env,
)
from app.conversation.transport import parse_request as parse_turn_request
from app.errors import E_PARSE
from app.retrieval.corpus import parse_passage_id
from app.retrieval.errors import CorpusError, RetrievalError
from app.retrieval.service import RetrievalRuntime, RetrievalUnavailable
from app.retrieval.transport import build_ask_result, build_evidence
from app.validate import validate_document
from app.verification import VerificationError
from app.verification.service import VerifierBusy, VerifierRuntime, VerifierUnavailable
from app.verification.transport import (
    UnknownPassage,
    build_response,
    parse_request,
    resolve_evidence,
)

E_ASK_REQUEST = "E_ASK_REQUEST"
E_RETRIEVAL_UNAVAILABLE = "E_RETRIEVAL_UNAVAILABLE"
E_RETRIEVAL_FAILED = "E_RETRIEVAL_FAILED"
E_EVIDENCE_INPUT = "E_EVIDENCE_INPUT"
E_EVIDENCE_UNKNOWN = "E_EVIDENCE_UNKNOWN"
E_EVIDENCE_CORRUPT = "E_EVIDENCE_CORRUPT"
E_VERIFY_REQUEST = "E_VERIFY_REQUEST"
E_VERIFIER_UNAVAILABLE = "E_VERIFIER_UNAVAILABLE"
E_VERIFIER_DEADLINE = "E_VERIFIER_DEADLINE"

MAX_QUESTION_CODE_POINTS = 500
_NO_STORE = {"cache-control": "no-store"}


def create_app(
    runtime: RetrievalRuntime | None = None,
    verifier: VerifierRuntime | None = None,
    conversation: Any | None = None,
) -> FastAPI:
    """Create an app with one retrieval runtime loaded once."""
    retrieval = runtime if runtime is not None else RetrievalRuntime.from_env()
    retrieval.load()
    application = FastAPI(
        title="Vigilante API",
        version="0.5.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    application.state.retrieval = retrieval
    application.state.verifier = verifier if verifier is not None else VerifierRuntime.from_env()
    application.state.conversation = (
        conversation if conversation is not None else conversation_runtime_from_env()
    )
    application.add_api_route("/health", health, methods=["GET"])
    application.add_api_route("/v1/validate", validate, methods=["POST"])
    application.add_api_route("/v1/ask", ask_endpoint, methods=["POST"])
    application.add_api_route("/v1/evidence", evidence_endpoint, methods=["GET"])
    application.add_api_route("/v1/verify", verify_endpoint, methods=["POST"])
    application.add_api_route("/v1/conversation/turn", conversation_turn, methods=["POST"])
    return application


def health() -> dict[str, str]:
    return {"status": "ok"}


async def validate(request: Request) -> Response:
    try:
        body = (await request.body()).decode("utf-8")
    except UnicodeDecodeError:
        return _validation_error(E_PARSE, "/")
    result: dict[str, Any] = validate_document(body)
    if not result["valid"]:
        return _validation_error(result["code"], result["path"])
    return Response(content=body, media_type="application/json")


async def ask_endpoint(request: Request) -> Response:
    """Validate one question, then stream started and one result or error."""
    try:
        snapshot = _runtime(request).require_ready()
    except RetrievalUnavailable:
        return _retrieval_unavailable()

    payload = await _read_ask_payload(request)
    if payload is None:
        return _api_error(
            422,
            E_ASK_REQUEST,
            "Request body must be a JSON object with one question string.",
        )
    question = payload.strip()
    if not 1 <= len(question) <= MAX_QUESTION_CODE_POINTS or _has_surrogate(question):
        return _api_error(
            422,
            E_ASK_REQUEST,
            f"Question must be 1-{MAX_QUESTION_CODE_POINTS} characters after trimming.",
        )

    request_id = uuid.uuid4().hex
    headers = {**_NO_STORE, "x-request-id": request_id}

    async def events() -> AsyncIterator[bytes]:
        yield _ndjson(
            {
                "request_id": request_id,
                "seq": 0,
                "type": "started",
                "corpus": {
                    "name": snapshot.corpus.name,
                    "manifest_digest": snapshot.corpus.manifest_digest,
                    "source_count": snapshot.corpus.source_count,
                    "passage_count": snapshot.corpus.passage_count,
                },
            }
        )
        try:
            result = await run_in_threadpool(build_ask_result, snapshot.index, question)
        except Exception:
            # Retrieval and integrity failures become one terminal, safe event.
            # The event loop never runs the blocking retrieval itself.
            yield _ndjson(
                {
                    "request_id": request_id,
                    "seq": 1,
                    "type": "error",
                    "error": {
                        "code": E_RETRIEVAL_FAILED,
                        "message": "The answer could not be produced.",
                    },
                }
            )
            return
        yield _ndjson(
            {
                "request_id": request_id,
                "seq": 1,
                "type": "result",
                "result": result,
            }
        )

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson; charset=utf-8",
        headers=headers,
    )


async def evidence_endpoint(request: Request) -> Response:
    """Return one exact cited span with bounded context from the active index."""
    try:
        snapshot = _runtime(request).require_ready()
    except RetrievalUnavailable:
        return _retrieval_unavailable()

    params = request.query_params
    passage_ids = params.getlist("passage_id")
    if set(params.keys()) != {"passage_id"} or len(passage_ids) != 1:
        return _api_error(
            422,
            E_EVIDENCE_INPUT,
            "Supply exactly one passage_id query parameter.",
        )
    passage_id = passage_ids[0]
    if not passage_id:
        return _api_error(422, E_EVIDENCE_INPUT, "passage_id must not be empty.")
    try:
        parse_passage_id(passage_id)
    except CorpusError:
        return _api_error(422, E_EVIDENCE_INPUT, "passage_id is malformed.")
    if passage_id not in snapshot.index.passages:
        return _api_error(404, E_EVIDENCE_UNKNOWN, "The passage is not in the active index.")
    try:
        record = await run_in_threadpool(build_evidence, snapshot.index, passage_id)
    except RetrievalError:
        return _api_error(
            409,
            E_EVIDENCE_CORRUPT,
            "The cited evidence could not be verified; rebuild the index.",
        )
    return JSONResponse(record, headers=_NO_STORE)


async def verify_endpoint(request: Request) -> Response:
    """Check up to five claims, each against one passage in the active index."""
    verifier = cast(VerifierRuntime, request.app.state.verifier)
    try:
        approved = verifier.require_ready()
    except VerifierUnavailable:
        return _verifier_unavailable()
    try:
        snapshot = _runtime(request).require_ready()
    except RetrievalUnavailable:
        return _retrieval_unavailable()

    deadline = time.monotonic() + verifier.deadline_seconds
    try:
        body = await asyncio.wait_for(
            _read_bounded(request, verifier.max_body_bytes), verifier.deadline_seconds
        )
        claims = parse_request(body)
        evidence = await asyncio.wait_for(
            run_in_threadpool(resolve_evidence, snapshot.index, claims),
            deadline - time.monotonic(),
        )
        try:
            scored = await verifier.score(
                [item.pair for item in evidence], deadline - time.monotonic()
            )
        except VerificationError:
            # A model-side failure is not a client error.
            return _verifier_unavailable()
        response = build_response(
            snapshot.index,
            uuid.uuid4().hex,
            snapshot.corpus.manifest_digest,
            claims,
            evidence,
            scored,
            approved.model.version,
            approved.temperature,
            approved.threshold,
        )
    except VerificationError:
        return _api_error(
            422,
            E_VERIFY_REQUEST,
            "Send one to five unique claims of 1-500 characters, each with one passage_id.",
        )
    except UnknownPassage:
        return _api_error(404, E_EVIDENCE_UNKNOWN, "The passage is not in the active index.")
    except RetrievalError:
        return _api_error(
            409,
            E_EVIDENCE_CORRUPT,
            "The cited evidence could not be verified; rebuild the index.",
        )
    except TimeoutError:
        return _api_error(504, E_VERIFIER_DEADLINE, "The claim check exceeded its deadline.")
    except VerifierBusy:
        return _verifier_unavailable()
    except Exception:
        # Inference failures never become verdicts and never echo claim text.
        return _verifier_unavailable()
    return JSONResponse(response, headers=_NO_STORE)


async def conversation_turn(request: Request) -> Response:
    """Run one conversational turn as an NDJSON stream of checked events."""
    conversation = request.app.state.conversation
    if conversation is None:
        return _api_error(
            503,
            E_CONVERSATION_UNAVAILABLE,
            "Conversation mode is unavailable; no adopted policy is active.",
        )
    try:
        snapshot = _runtime(request).require_ready()
    except RetrievalUnavailable:
        return _retrieval_unavailable()
    body = await asyncio.wait_for(_read_bounded(request, 16384), 10.0)
    try:
        turn = parse_turn_request(body)
    except ConversationError:
        return _api_error(
            422,
            E_CONVERSATION_REQUEST,
            "Send one trimmed question of 1-500 code points with an optional session.",
        )

    corpus = {
        "name": snapshot.corpus.name,
        "manifest_digest": snapshot.corpus.manifest_digest,
        "source_count": snapshot.corpus.source_count,
        "passage_count": snapshot.corpus.passage_count,
    }
    request_id = uuid.uuid4().hex

    async def events() -> AsyncIterator[bytes]:
        async for event in conversation.run_turn(snapshot.index, corpus, turn):
            yield _ndjson(event)

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson; charset=utf-8",
        headers={**_NO_STORE, "x-request-id": request_id},
    )


async def _read_bounded(request: Request, limit: int) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise VerificationError("request body is too large")
    return bytes(body)


def _verifier_unavailable() -> JSONResponse:
    return _api_error(
        503,
        E_VERIFIER_UNAVAILABLE,
        "Claim checking is unavailable; no approved verifier is active.",
    )


def _runtime(request: Request) -> RetrievalRuntime:
    return cast(RetrievalRuntime, request.app.state.retrieval)


async def _read_ask_payload(request: Request) -> str | None:
    try:
        body = (await request.body()).decode("utf-8")
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"question"}:
        return None
    question = payload["question"]
    if not isinstance(question, str):
        return None
    return question


def _has_surrogate(value: str) -> bool:
    return any(0xD800 <= ord(character) <= 0xDFFF for character in value)


def _ndjson(event: dict[str, Any]) -> bytes:
    return (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _validation_error(code: str, path: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "path": path}}, status_code=422)


def _api_error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message}},
        status_code=status,
        headers=_NO_STORE,
    )


def _retrieval_unavailable() -> JSONResponse:
    return _api_error(
        503,
        E_RETRIEVAL_UNAVAILABLE,
        "Retrieval is unavailable; prepare the local index and restart the API.",
    )


app = create_app()
