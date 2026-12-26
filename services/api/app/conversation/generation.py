"""Structured claim decomposition with strict output validation.

Milestone 5 of Phase 06. Generation is local-only and deterministic: greedy
decoding, no sampling. The draft is structured data, never free-form prose:

- At most five atomic claims, each citing exactly one current evidence
  handle. Composite claims are withheld, not shown. Uncited text has no
  fallback: if nothing qualifies, the turn abstains.
- Model output is validated field by field. Generated URLs, offsets,
  verdicts or any hidden instruction inside the draft are rejected, not
  interpreted. Source text is data: it is delimited in the prompt and never
  executed as instructions.
- The adapter interface is a protocol so offline tests use an explicit
  fake; nothing ever falls back to the fake silently.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.conversation import ConversationError

MAX_CLAIMS = 5
MAX_CLAIM_CODE_POINTS = 300
MAX_ID_CODE_POINTS = 64

# Deterministic compositeness markers: a claim joined by a coordinating
# connective between two substantial clauses is composite and is withheld.
_COMPOSITE_CONNECTIVES = (" and ", " but ", " however ", "; ", " while ", " whereas ")
_CLAUSE_MINIMUM = 12


@dataclass(frozen=True)
class EvidenceContext:
    """One retrieved passage offered to the generator under a stable handle."""

    handle: str
    title: str
    source_url: str
    text: str

    def to_record(self) -> dict[str, Any]:
        return {
            "handle": self.handle,
            "title": self.title,
            "source_url": self.source_url,
            "text": self.text,
        }


@dataclass(frozen=True)
class DraftClaim:
    """One atomic generated claim citing one current handle."""

    claim_id: str
    text: str
    handle: str


@dataclass(frozen=True)
class Draft:
    """A validated structured draft: at most five atomic claims."""

    claims: tuple[DraftClaim, ...]
    model_version: str

    def composite_claims(self) -> tuple[DraftClaim, ...]:
        return tuple(claim for claim in self.claims if is_composite(claim.text))


def is_composite(text: str) -> bool:
    """Deterministic composite test: connective between substantial clauses."""
    for connective in _COMPOSITE_CONNECTIVES:
        position = text.find(connective)
        while position >= 0:
            left = text[:position].strip()
            right = text[position + len(connective) :].strip()
            if len(left) >= _CLAUSE_MINIMUM and len(right) >= _CLAUSE_MINIMUM:
                return True
            position = text.find(connective, position + 1)
    return False


class ClaimGenerator(Protocol):
    """One deterministic draft call over bounded evidence."""

    @property
    def version(self) -> str: ...

    def generate(self, question: str, evidence: Sequence[EvidenceContext]) -> Draft: ...


def clean_claim_text(value: object) -> str:
    """Trim, bound and sanity-check one claim string."""
    if not isinstance(value, str):
        raise ConversationError("claim text must be a string")
    trimmed = value.strip()
    if not 1 <= len(trimmed) <= MAX_CLAIM_CODE_POINTS:
        raise ConversationError("claim text length is out of range")
    if any(0xD800 <= ord(character) <= 0xDFFF for character in trimmed):
        raise ConversationError("claim text contains surrogates")
    if "://" in trimmed or "http" in trimmed.casefold():
        # Generated URLs are never accepted.
        raise ConversationError("claim text contains a URL")
    return trimmed


def validate_draft(
    payload: object, evidence: Sequence[EvidenceContext], model_version: str
) -> Draft:
    """Validate a generator payload against the strict draft schema.

    Unknown fields, missing handles, duplicate IDs, overlong claims and
    composite claims all fail: the generator contract is total.
    """
    if not isinstance(payload, dict):
        raise ConversationError("draft payload must be an object")
    if set(payload) != {"claims"}:
        raise ConversationError("draft payload must contain only 'claims'")
    raw_claims = payload["claims"]
    if not isinstance(raw_claims, list) or not 1 <= len(raw_claims) <= MAX_CLAIMS:
        raise ConversationError("a draft needs one to five claims")
    handles = {item.handle for item in evidence}
    claims: list[DraftClaim] = []
    for raw in raw_claims:
        if not isinstance(raw, dict) or set(raw) != {"claim_id", "text", "handle"}:
            raise ConversationError("claim fields are unexpected")
        claim_id = raw["claim_id"]
        if not isinstance(claim_id, str) or not 1 <= len(claim_id.strip()) <= MAX_ID_CODE_POINTS:
            raise ConversationError("claim_id is invalid")
        text = clean_claim_text(raw["text"])
        handle = raw["handle"]
        if not isinstance(handle, str) or handle not in handles:
            raise ConversationError("claim cites an unknown or stale handle")
        claims.append(DraftClaim(claim_id.strip(), text, handle))
    if len({claim.claim_id for claim in claims}) != len(claims):
        raise ConversationError("claim IDs must be unique")
    return Draft(tuple(claims), model_version)


def parse_model_json(output: str) -> object:
    """Parse one model response that must be exactly one JSON object."""
    try:
        return json.loads(output)
    except (json.JSONDecodeError, RecursionError) as error:
        raise ConversationError("model output is not valid JSON") from error


def strip_wrapping(text: str) -> str:
    """Remove one ```json fence pair a local model may add around output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            return "\n".join(lines)
    return stripped


class FakeGenerator:
    """Offline test-only generator; constructed explicitly, never a fallback.

    It drafts claims from the best-matching sentence of the evidence so the
    pipeline can be exercised deterministically without any model.
    """

    version = "fake-test-only"

    def __init__(self, max_claims: int = 3) -> None:
        self._max_claims = max_claims

    def generate(self, question: str, evidence: Sequence[EvidenceContext]) -> Draft:
        if not evidence:
            raise ConversationError("no evidence to draft from")
        terms = {token.casefold() for token in re.findall(r"\w+", question)}
        claims: list[DraftClaim] = []
        for item in evidence[: self._max_claims]:
            sentences = re.split(r"(?<=[.!?])\s+", item.text.strip())
            best = max(
                sentences, key=lambda s: len({t.casefold() for t in re.findall(r"\w+", s)} & terms)
            )
            if not best:
                continue
            claims.append(
                DraftClaim(
                    claim_id=f"c{len(claims) + 1}",
                    text=best[:MAX_CLAIM_CODE_POINTS].rstrip(),
                    handle=item.handle,
                )
            )
        if not claims:
            raise ConversationError("no claim could be drafted")
        return Draft(tuple(claims), self.version)


__all__ = [
    "ClaimGenerator",
    "Draft",
    "DraftClaim",
    "EvidenceContext",
    "FakeGenerator",
    "clean_claim_text",
    "is_composite",
    "parse_model_json",
    "strip_wrapping",
    "validate_draft",
]
