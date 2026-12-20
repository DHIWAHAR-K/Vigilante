"""Semantic validation of Vigilante evidence bundles.

The pipeline has three stages, executed in a fixed order so that the Python
and TypeScript runtimes reject documents with identical error codes and JSON
Pointer paths:

1. Strict JSON parsing (no NaN or Infinity literals).
2. Version check, then the shared JSON Schema draft 2020-12 bundle.
3. Semantic cross-field checks (identifiers, offsets, references, statuses).

Offset arithmetic uses zero-based half-open Unicode code point ranges with no
normalization, matching the TypeScript implementation which converts strings
to code point arrays before slicing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

from jsonschema import Draft202012Validator

from app.errors import (
    E_DUPLICATE_ID,
    E_DUPLICATE_VERDICT,
    E_EXTRA_VERDICT,
    E_MISSING_VERDICT,
    E_NONFINITE,
    E_OFFSETS,
    E_PARSE,
    E_PASSAGE_ID,
    E_SCHEMA,
    E_SLICE,
    E_SOURCE_MISMATCH,
    E_STATUS,
    E_UNRESOLVED_REF,
    E_VERSION,
    BundleValidationError,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "contracts" / "v1" / "bundle.schema.json"
_VALIDATOR = Draft202012Validator(json.loads(_SCHEMA_PATH.read_text(encoding="utf-8")))


def _reject_constant(literal: str) -> None:
    raise ValueError(f"nonfinite JSON literal: {literal}")


def parse(text: str) -> object:
    """Parse a bundle document, rejecting malformed JSON and nonfinite literals."""
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError):
        raise BundleValidationError(E_PARSE, "/") from None


def check(data: object) -> None:
    """Validate a parsed bundle against the schema and every semantic rule."""
    if isinstance(data, dict) and "schema_version" in data and data["schema_version"] != "1":
        raise BundleValidationError(E_VERSION, "/schema_version")
    _check_scores_finite(data)
    for error in _VALIDATOR.iter_errors(data):
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise BundleValidationError(E_SCHEMA, path)

    bundle = cast("dict[str, Any]", data)
    questions = cast("list[Any]", bundle["questions"])
    passages = cast("list[Any]", bundle["passages"])
    claims = cast("list[Any]", bundle["claims"])
    verdicts = cast("list[Any]", bundle["verdicts"])

    _check_unique_ids(questions, "questions")
    _check_unique_ids(passages, "passages")
    _check_unique_ids(claims, "claims")
    _check_passage_ids(passages)
    _check_source_metadata(passages)
    _check_offsets(passages)
    _check_references(questions, passages, claims)
    _check_verdicts(passages, claims, verdicts)
    _check_status(questions, claims)


def validate_document(text: str) -> dict[str, Any]:
    """Run the full pipeline and return a serializable result."""
    try:
        bundle = parse(text)
        check(bundle)
    except BundleValidationError as error:
        return {"valid": False, "code": error.code, "path": error.path}
    return {"valid": True, "bundle": bundle}


def _check_scores_finite(data: object) -> None:
    """Reject nonfinite scores before the schema runs.

    Runtimes disagree about whether Infinity is a valid schema "number"
    (jsonschema accepts it, Ajv rejects it), so both check finiteness first
    and report E_NONFINITE identically.
    """
    if not isinstance(data, dict):
        return
    passages = data.get("passages")
    if isinstance(passages, list):
        for i, passage in enumerate(passages):
            if not isinstance(passage, dict):
                continue
            score = passage.get("retrieval_score")
            if isinstance(score, float) and not math.isfinite(score):
                raise BundleValidationError(E_NONFINITE, f"/passages/{i}/retrieval_score")
    verdicts = data.get("verdicts")
    if isinstance(verdicts, list):
        for i, verdict in enumerate(verdicts):
            if not isinstance(verdict, dict):
                continue
            score = verdict.get("score")
            if isinstance(score, float) and not math.isfinite(score):
                raise BundleValidationError(E_NONFINITE, f"/verdicts/{i}/score")


def _check_unique_ids(items: list[Any], kind: str) -> None:
    seen: set[str] = set()
    for i, item in enumerate(items):
        identifier = item["id"]
        if identifier in seen:
            raise BundleValidationError(E_DUPLICATE_ID, f"/{kind}/{i}/id")
        seen.add(identifier)


def _check_passage_ids(passages: list[Any]) -> None:
    for i, passage in enumerate(passages):
        snapshot_id = passage["snapshot_id"]
        source_id = passage["source_id"]
        if ":" in snapshot_id:
            raise BundleValidationError(E_PASSAGE_ID, f"/passages/{i}/snapshot_id")
        if ":" in source_id:
            raise BundleValidationError(E_PASSAGE_ID, f"/passages/{i}/source_id")
        # The schema guarantees integral values, but JSON preserves each
        # token's numeric form: 27, 27.0 and 2.7e1 all arrive here and must
        # format as "27". Cast to int without mutating the document.
        start = int(passage["start"])
        end = int(passage["end"])
        expected_id = f"{snapshot_id}:{source_id}:{start}:{end}"
        if passage["id"] != expected_id:
            raise BundleValidationError(E_PASSAGE_ID, f"/passages/{i}/id")


def _check_source_metadata(passages: list[Any]) -> None:
    seen: dict[tuple[str, str], tuple[str, str]] = {}
    for i, passage in enumerate(passages):
        key = (passage["snapshot_id"], passage["source_id"])
        record = (passage["source_url"], passage["source_text"])
        previous = seen.get(key)
        if previous is None:
            seen[key] = record
        elif previous[0] != record[0]:
            raise BundleValidationError(E_SOURCE_MISMATCH, f"/passages/{i}/source_url")
        elif previous[1] != record[1]:
            raise BundleValidationError(E_SOURCE_MISMATCH, f"/passages/{i}/source_text")


def _check_offsets(passages: list[Any]) -> None:
    for i, passage in enumerate(passages):
        source_text = passage["source_text"]
        # Schema-verified integral values; cast for bounds and slicing so
        # integral float tokens (27.0, 2.7e1) behave exactly like 27.
        start = int(passage["start"])
        end = int(passage["end"])
        if end > len(source_text):
            raise BundleValidationError(E_OFFSETS, f"/passages/{i}/end")
        if start >= end:
            raise BundleValidationError(E_OFFSETS, f"/passages/{i}/start")
        if start < 0:
            raise BundleValidationError(E_OFFSETS, f"/passages/{i}/start")
        if source_text[start:end] != passage["text"]:
            raise BundleValidationError(E_SLICE, f"/passages/{i}/text")


def _check_references(questions: list[Any], passages: list[Any], claims: list[Any]) -> None:
    question_ids = {question["id"] for question in questions}
    passage_ids = {passage["id"] for passage in passages}
    for i, claim in enumerate(claims):
        if claim["question_id"] not in question_ids:
            raise BundleValidationError(E_UNRESOLVED_REF, f"/claims/{i}/question_id")
        for j, passage_id in enumerate(claim["passage_ids"]):
            if passage_id not in passage_ids:
                raise BundleValidationError(E_UNRESOLVED_REF, f"/claims/{i}/passage_ids/{j}")


def _check_verdicts(passages: list[Any], claims: list[Any], verdicts: list[Any]) -> None:
    claim_citations = {claim["id"]: set(claim["passage_ids"]) for claim in claims}
    passage_ids = {passage["id"] for passage in passages}
    seen_pairs: set[tuple[str, str]] = set()
    for i, verdict in enumerate(verdicts):
        if verdict["claim_id"] not in claim_citations:
            raise BundleValidationError(E_UNRESOLVED_REF, f"/verdicts/{i}/claim_id")
        if verdict["passage_id"] not in passage_ids:
            raise BundleValidationError(E_UNRESOLVED_REF, f"/verdicts/{i}/passage_id")
        cited = claim_citations[verdict["claim_id"]]
        if verdict["passage_id"] not in cited:
            raise BundleValidationError(E_EXTRA_VERDICT, f"/verdicts/{i}/passage_id")
        pair = (verdict["claim_id"], verdict["passage_id"])
        if pair in seen_pairs:
            raise BundleValidationError(E_DUPLICATE_VERDICT, f"/verdicts/{i}")
        seen_pairs.add(pair)
    for i, claim in enumerate(claims):
        for j, passage_id in enumerate(claim["passage_ids"]):
            if (claim["id"], passage_id) not in seen_pairs:
                raise BundleValidationError(E_MISSING_VERDICT, f"/claims/{i}/passage_ids/{j}")


def _check_status(questions: list[Any], claims: list[Any]) -> None:
    questions_with_claims = {claim["question_id"] for claim in claims}
    for i, question in enumerate(questions):
        has_claims = question["id"] in questions_with_claims
        if question["status"] == "answered" and not has_claims:
            raise BundleValidationError(E_STATUS, f"/questions/{i}")
        if question["status"] == "abstained" and has_claims:
            raise BundleValidationError(E_STATUS, f"/questions/{i}")
