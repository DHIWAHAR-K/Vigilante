"""Cross-record validation rules for contract v1.

The JSON Schema in contracts/schema/v1.json covers per-record shape. The rules
here cover what a single schema cannot: duplicate IDs, dangling references,
out-of-range citation spans, offset math, and verdict score/version pairing.

Offsets are zero-based Unicode code points with an exclusive end, applied to
the original stored text. Python string indexing already counts code points,
so no conversion is needed here.
"""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from app.contracts.v1 import FixtureBundle, VerdictStatus

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "contracts" / "schema" / "v1.json"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "v1" / "core.json"


class BundleValidationError(ValueError):
    """Raised when a bundle violates a cross-record contract rule."""


def _schema_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def load_fixture_bundle() -> FixtureBundle:
    """Load the bundled synthetic fixture from tests/fixtures and validate it."""
    return validate_bundle(json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))


def validate_bundle(data: object) -> FixtureBundle:
    """Validate raw data against the JSON Schema and the cross-record rules."""
    errors = sorted(_schema_validator().iter_errors(data), key=lambda e: list(e.absolute_path))
    if errors:
        details = "; ".join(
            f"{''.join(f'[{p!r}]' for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in errors[:5]
        )
        raise BundleValidationError(f"schema violation: {details}")
    bundle = FixtureBundle.model_validate(data)
    _check_cross_record_rules(bundle)
    return bundle


def _check_cross_record_rules(bundle: FixtureBundle) -> None:
    _require_unique("question", [q.id for q in bundle.questions])
    _require_unique("passage", [p.id for p in bundle.passages])
    _require_unique("claim", [c.id for c in bundle.claims])

    for passage in bundle.passages:
        if passage.article_end <= passage.article_start:
            raise BundleValidationError(
                f"passage {passage.id!r}: article_end ({passage.article_end}) must be greater "
                f"than article_start ({passage.article_start})"
            )
        if passage.article_end - passage.article_start != len(passage.text):
            raise BundleValidationError(
                f"passage {passage.id!r}: article span length "
                f"({passage.article_end - passage.article_start}) does not match text length "
                f"({len(passage.text)})"
            )

    question_ids = {q.id for q in bundle.questions}
    passage_ids = {p.id for p in bundle.passages}
    claim_ids = {c.id for c in bundle.claims}

    for claim in bundle.claims:
        if claim.question_id not in question_ids:
            raise BundleValidationError(
                f"claim {claim.id!r}: dangling question reference {claim.question_id!r}"
            )
        for citation in claim.citations:
            if citation.passage_id not in passage_ids:
                raise BundleValidationError(
                    f"claim {claim.id!r}: dangling passage reference {citation.passage_id!r}"
                )

    for claim in bundle.claims:
        for citation in claim.citations:
            passage = next(p for p in bundle.passages if p.id == citation.passage_id)
            check_citation_span(citation.start, citation.end, len(passage.text), claim.id)

    for verdict in bundle.verdicts:
        if verdict.claim_id not in claim_ids:
            raise BundleValidationError(
                f"verdict for {verdict.claim_id!r}: dangling claim reference"
            )
        if verdict.score is not None and not verdict.model_version:
            raise BundleValidationError(
                f"verdict for {verdict.claim_id!r}: model-scored verdicts require a model version"
            )
        if verdict.model_version and verdict.score is None:
            raise BundleValidationError(
                f"verdict for {verdict.claim_id!r}: model-versioned verdicts require a score"
            )

    for claim_id in bundle.expected:
        if claim_id not in claim_ids:
            raise BundleValidationError(
                f"expected label for {claim_id!r}: dangling claim reference"
            )


def check_citation_span(start: int, end: int, text_length: int, context: str = "") -> None:
    """Reject empty or out-of-range spans. Raises BundleValidationError."""
    where = f" ({context})" if context else ""
    if end <= start:
        raise BundleValidationError(
            f"citation span [{start}, {end}) is empty or inverted{where}"
        )
    if end > text_length:
        raise BundleValidationError(
            f"citation span [{start}, {end}) exceeds passage length {text_length}{where}"
        )


def extract_cited_text(passage_text: str, start: int, end: int) -> str:
    """Return the cited span from passage text using code-point offsets."""
    return passage_text[start:end]


def _require_unique(kind: str, ids: list[str]) -> None:
    seen: set[str] = set()
    for record_id in ids:
        if record_id in seen:
            raise BundleValidationError(f"duplicate {kind} id {record_id!r}")
        seen.add(record_id)


def display_verdicts(bundle: FixtureBundle) -> dict[str, VerdictStatus]:
    """Verdicts as displayed: any claim without an explicit verdict is unverified."""
    shown = {claim.id: VerdictStatus.unverified for claim in bundle.claims}
    for verdict in bundle.verdicts:
        shown[verdict.claim_id] = verdict.status
    return shown
