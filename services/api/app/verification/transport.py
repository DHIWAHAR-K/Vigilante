"""Request parsing and response records for ``/v1/verify``.

Clients name claims and passage IDs; source text is only ever read from the
active index. Successful pairs are re-validated through the v1 bundle contract.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.errors import BundleValidationError
from app.retrieval.answer import passage_only_bundle, show
from app.retrieval.corpus import parse_passage_id
from app.retrieval.errors import CorpusError, RetrievalError
from app.retrieval.ranking import RetrievalIndex
from app.validate import check
from app.verification import POLICY_VERSION, VerificationError
from app.verification.pairs import Pair
from app.verification.policy import UNAVAILABLE, Scored, decide

SCHEMA_VERSION = "1"
MAX_CLAIMS = 5
MAX_CLAIM_CODE_POINTS = 500
MAX_ID_CODE_POINTS = 64


@dataclass(frozen=True)
class ClaimRequest:
    claim_id: str
    text: str
    passage_id: str


@dataclass(frozen=True)
class Evidence:
    record: dict[str, Any]
    pair: Pair


class UnknownPassage(Exception):
    pass


def _clean(value: object, limit: int) -> str:
    if not isinstance(value, str) or any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise VerificationError("expected a Unicode string")
    trimmed = value.strip()
    if not 1 <= len(trimmed) <= limit:
        raise VerificationError("string length is out of range")
    return trimmed


def parse_request(body: bytes) -> list[ClaimRequest]:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise VerificationError("body is not UTF-8 JSON") from None
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "claims"}:
        raise VerificationError("unexpected request fields")
    claims = payload["claims"]
    if payload["schema_version"] != SCHEMA_VERSION or not isinstance(claims, list):
        raise VerificationError("unsupported request version or shape")
    if not 1 <= len(claims) <= MAX_CLAIMS:
        raise VerificationError("expected one to five claims")
    parsed: list[ClaimRequest] = []
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"claim_id", "text", "passage_id"}:
            raise VerificationError("unexpected claim fields")
        passage_id = claim["passage_id"]
        if not isinstance(passage_id, str):
            raise VerificationError("passage_id must be a string")
        try:
            parse_passage_id(passage_id)
        except CorpusError:
            raise VerificationError("passage_id is malformed") from None
        parsed.append(
            ClaimRequest(
                _clean(claim["claim_id"], MAX_ID_CODE_POINTS),
                _clean(claim["text"], MAX_CLAIM_CODE_POINTS),
                passage_id,
            )
        )
    if len({claim.claim_id for claim in parsed}) != len(parsed):
        raise VerificationError("claim IDs must be unique")
    return parsed


def resolve_evidence(index: RetrievalIndex, claims: Sequence[ClaimRequest]) -> list[Evidence]:
    """Reopen every cited span, checking identity, offsets and digest."""
    if any(claim.passage_id not in index.passages for claim in claims):
        raise UnknownPassage()
    resolved = []
    for claim in claims:
        snapshot_id, source_id, start, end = parse_passage_id(claim.passage_id)
        record = show(index, claim.passage_id)
        if (
            record["snapshot_id"] != snapshot_id
            or record["source_id"] != source_id
            or record["start"] != start
            or record["end"] != end
        ):
            raise RetrievalError("evidence identity mismatch; rebuild the index")
        resolved.append(Evidence(record, Pair(claim.claim_id, record["text"], claim.text)))
    return resolved


def _validated_verdict(index: RetrievalIndex, claim: ClaimRequest, verdict: dict[str, Any]) -> None:
    bundle = passage_only_bundle(index, claim.passage_id, 0.0)
    bundle["questions"] = [{"id": "q", "text": "claim check", "status": "answered"}]
    bundle["claims"] = [
        {
            "id": claim.claim_id,
            "question_id": "q",
            "text": claim.text,
            "passage_ids": [claim.passage_id],
        }
    ]
    bundle["verdicts"] = [verdict]
    check(bundle)


def build_response(
    index: RetrievalIndex,
    request_id: str,
    manifest_digest: str,
    claims: Sequence[ClaimRequest],
    evidence: Sequence[Evidence],
    scored: Sequence[Scored],
    model_version: str,
    temperature: float,
    threshold: float,
) -> dict[str, Any]:
    results = []
    for claim, item, output in zip(claims, evidence, scored, strict=True):
        decision = decide(output, temperature, threshold)
        kind, reason, verdict = decision.decision, decision.reason, None
        if decision.label is not None:
            verdict = {
                "claim_id": claim.claim_id,
                "passage_id": claim.passage_id,
                "label": decision.label,
                "score": decision.score,
                "model_version": model_version,
            }
            try:
                _validated_verdict(index, claim, verdict)
            except BundleValidationError:
                kind, reason, verdict = UNAVAILABLE, "verdict_failed_contract", None
        results.append(
            {
                "claim_id": claim.claim_id,
                "passage_id": claim.passage_id,
                "text_sha256": item.record["text_sha256"],
                "start": item.record["start"],
                "end": item.record["end"],
                "model_version": model_version,
                "policy_version": POLICY_VERSION,
                "decision": kind,
                "reason": reason,
                "verdict": verdict,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "manifest_digest": manifest_digest,
        "checkpoint_approved": True,
        "results": results,
    }
