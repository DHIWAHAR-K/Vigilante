"""Contract v1 round-trip tests on the Python side.

The same fixture file is validated and sliced in TypeScript under
web/src/__tests__, so both languages must agree on every offset.
"""

from typing import Any

import pytest

from app.contracts.v1 import Claim, FixtureBundle, Passage, VerdictStatus
from app.validation import (
    BundleValidationError,
    check_citation_span,
    display_verdicts,
    extract_cited_text,
    validate_bundle,
)


def _claim(bundle: FixtureBundle, claim_id: str) -> Claim:
    return next(c for c in bundle.claims if c.id == claim_id)


def _passage(bundle: FixtureBundle, passage_id: str) -> Passage:
    return next(p for p in bundle.passages if p.id == passage_id)


def _cited_text(bundle: FixtureBundle, claim_id: str) -> str:
    claim = _claim(bundle, claim_id)
    passage = _passage(bundle, claim.citations[0].passage_id)
    citation = claim.citations[0]
    return extract_cited_text(passage.text, citation.start, citation.end)


def test_fixture_validates(bundle: FixtureBundle) -> None:
    assert bundle.schema_version == "v1"
    assert len(bundle.questions) == 2
    assert len(bundle.claims) == 4


def test_supported_claim_span_selects_2024(bundle: FixtureBundle) -> None:
    assert _cited_text(bundle, "c1") == "2024"


def test_non_bmp_character_before_span_uses_code_points(bundle: FixtureBundle) -> None:
    passage = _passage(bundle, "p2")
    assert len(passage.text) == 32
    # UTF-16 code units would put the span one unit later; the contract forbids that.
    utf16_units = len(passage.text.encode("utf-16-le")) // 2
    assert utf16_units == 33
    assert _cited_text(bundle, "c4") == "2025"


def test_contradictory_claim_is_valid_but_never_auto_supported(bundle: FixtureBundle) -> None:
    claim = _claim(bundle, "c2")
    assert claim.citations, "contradictory claim must still cite a structurally valid span"
    assert _cited_text(bundle, "c2") == "2024"
    shown = display_verdicts(bundle)
    assert shown["c2"] == VerdictStatus.unverified
    assert bundle.expected["c2"] == VerdictStatus.contradicted


def test_missing_evidence_claim_has_no_citations(bundle: FixtureBundle) -> None:
    claim = _claim(bundle, "c3")
    assert claim.citations == []
    assert bundle.expected["c3"] == VerdictStatus.insufficient_evidence
    assert display_verdicts(bundle)["c3"] == VerdictStatus.unverified


def test_expected_labels_exist_for_every_claim(bundle: FixtureBundle) -> None:
    assert set(bundle.expected) == {c.id for c in bundle.claims}


def test_missing_passage_reference_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["claims"][0]["citations"][0]["passage_id"] = "does-not-exist"
    with pytest.raises(BundleValidationError, match="dangling passage"):
        validate_bundle(mutated_fixture)


def test_dangling_question_reference_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["claims"][0]["question_id"] = "does-not-exist"
    with pytest.raises(BundleValidationError, match="dangling question"):
        validate_bundle(mutated_fixture)


def test_duplicate_passage_ids_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["passages"][1]["id"] = "p1"
    with pytest.raises(BundleValidationError, match="duplicate passage id"):
        validate_bundle(mutated_fixture)


def test_out_of_range_span_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["claims"][0]["citations"][0]["end"] = 99
    with pytest.raises(BundleValidationError, match="exceeds passage length"):
        validate_bundle(mutated_fixture)


def test_empty_or_inverted_span_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["claims"][0]["citations"][0]["start"] = 22
    with pytest.raises(BundleValidationError):
        validate_bundle(mutated_fixture)


def test_wrong_schema_version_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["schema_version"] = "v2"
    with pytest.raises(BundleValidationError, match="schema violation"):
        validate_bundle(mutated_fixture)


def test_scored_verdict_without_model_version_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["verdicts"][0] = {"claim_id": "c1", "status": "supported", "score": 0.9}
    with pytest.raises(BundleValidationError):
        validate_bundle(mutated_fixture)


def test_scored_verdict_with_model_version_accepted(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["verdicts"][0] = {
        "claim_id": "c1",
        "status": "supported",
        "score": 0.9,
        "model_version": "verifier-dev-0",
    }
    bundle = validate_bundle(mutated_fixture)
    assert display_verdicts(bundle)["c1"] == VerdictStatus.supported


def test_mismatched_article_offsets_rejected(mutated_fixture: dict[str, Any]) -> None:
    mutated_fixture["passages"][0]["article_end"] = 99
    with pytest.raises(BundleValidationError, match="article span length"):
        validate_bundle(mutated_fixture)


def test_check_citation_span_errors() -> None:
    with pytest.raises(BundleValidationError):
        check_citation_span(4, 4, 10)
    with pytest.raises(BundleValidationError):
        check_citation_span(5, 4, 10)
    with pytest.raises(BundleValidationError):
        check_citation_span(0, 11, 10)
