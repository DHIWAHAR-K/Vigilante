"""v2 authoring: validation, leakage, disjointness and human sign-off."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.conversation import ConversationError
from app.conversation.v2 import authoring
from app.conversation.v2.authoring import (
    V2Case,
    synthetic_smoke_cases,
)
from app.neural_ranking.settings import write_json


def _write_cases(path: Path, cases: list[V2Case]) -> Path:
    write_json(
        path,
        {
            "version": "conversation-v2-1",
            "split": "calibration",
            "cases": [
                {
                    "id": case.case_id,
                    "family": case.family,
                    "label": case.label,
                    "category": case.category,
                    "claim": case.claim,
                    "passage": case.passage,
                    "rationale": case.rationale,
                    "evidence_start": case.evidence_start,
                    "evidence_end": case.evidence_end,
                    "mandatory_wrong_date": case.mandatory_wrong_date,
                    "mandatory_negation": case.mandatory_negation,
                }
                for case in cases
            ],
        },
    )
    return path


def test_smoke_cases_load_and_validate(tmp_path: Path) -> None:
    cases = synthetic_smoke_cases()
    path = _write_cases(tmp_path / "cases.json", cases)
    loaded = authoring.load_v2_cases(path)
    assert [case.case_id for case in loaded] == [case.case_id for case in cases]


def test_authoring_validation_refuses_structural_errors(tmp_path: Path) -> None:
    cases = synthetic_smoke_cases()
    path = _write_cases(tmp_path / "cases.json", cases)
    document = json.loads(path.read_text(encoding="utf-8"))
    pristine = json.dumps(document)

    def rewrite(mutate: object) -> None:
        doc = json.loads(pristine)
        mutate(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")

    rewrite(lambda doc: doc["cases"][0].pop("rationale"))
    with pytest.raises(ConversationError):
        authoring.load_v2_cases(path)
    rewrite(lambda doc: doc["cases"][0].update(label="unknown"))
    with pytest.raises(ConversationError):
        authoring.load_v2_cases(path)
    rewrite(lambda doc: doc["cases"][0].update(evidence_start=500))
    with pytest.raises(ConversationError):
        authoring.load_v2_cases(path)
    rewrite(lambda doc: doc["cases"].append(dict(doc["cases"][0])))
    with pytest.raises(ConversationError, match="duplicate"):
        authoring.load_v2_cases(path)
    rewrite(lambda doc: doc.update(version="conversation-v1-1"))
    with pytest.raises(ConversationError):
        authoring.load_v2_cases(path)


def test_exclusion_inventory_covers_prior_material() -> None:
    inventory = authoring.exclusion_inventory()
    assert inventory["case_ids"]
    assert inventory["families"]
    assert inventory["texts"]


def test_disjointness_fails_closed_on_missing_sources(tmp_path: Path) -> None:
    with pytest.raises(ConversationError, match="cannot establish disjointness"):
        authoring.exclusion_inventory((tmp_path / "missing.json",))


def test_check_disjoint_refuses_overlap() -> None:
    cases = synthetic_smoke_cases()
    inventory = authoring.exclusion_inventory()
    authoring.check_disjoint(cases, inventory)
    prior_claim = next(iter(inventory["texts"]))
    overlapping = replace(cases[0], claim=prior_claim)
    with pytest.raises(ConversationError, match="claim"):
        authoring.check_disjoint([overlapping], inventory)
    with pytest.raises(ConversationError, match="family"):
        authoring.check_disjoint(
            [replace(cases[0], family=next(iter(inventory["families"])))], inventory
        )
    with pytest.raises(ConversationError, match="id"):
        authoring.check_disjoint(
            [replace(cases[0], case_id=next(iter(inventory["case_ids"])))], inventory
        )


def test_freeze_readiness_needs_balance_and_controls() -> None:
    cases = synthetic_smoke_cases()
    authoring.validate_freeze_readiness(cases, minimum_per_label=3)
    stripped = [
        replace(case, mandatory_wrong_date=False, mandatory_negation=False) for case in cases
    ]
    with pytest.raises(ConversationError, match="mandatory"):
        authoring.validate_freeze_readiness(stripped, minimum_per_label=3)
    only_supported = [case for case in cases if case.label == "supported"]
    with pytest.raises(ConversationError, match="unbalanced"):
        authoring.validate_freeze_readiness(only_supported, minimum_per_label=3)


def test_signoff_requires_a_human_and_matching_digests() -> None:
    cases = synthetic_smoke_cases()
    digests = authoring.digests_for_signoff(cases)
    signoff = {"reviewer": "Dhiwahar K Adhithya", "approved": True, **digests}
    assert authoring.verify_signoff(signoff, cases) == "Dhiwahar K Adhithya"
    # Model-generated or empty reviewers refuse.
    for bad in ("", "model", "AI", "synthetic"):
        with pytest.raises(ConversationError, match="human"):
            authoring.verify_signoff({**signoff, "reviewer": bad}, cases)
    with pytest.raises(ConversationError, match="not approved"):
        authoring.verify_signoff({**signoff, "approved": False}, cases)
    # A digest mismatch refuses.
    with pytest.raises(ConversationError, match="does not match"):
        authoring.verify_signoff({**signoff, "labels_sha256": "0" * 64}, cases)
    # Changed cases refuse against the old sign-off.
    changed = [replace(cases[0], label="insufficient"), *cases[1:]]
    with pytest.raises(ConversationError):
        authoring.verify_signoff(signoff, changed)
    # Missing keys refuse.
    with pytest.raises(ConversationError, match="lacks required keys"):
        authoring.verify_signoff({"reviewer": "Dhiwahar K Adhithya", "approved": True}, cases)


def test_smoke_cases_are_disjoint_from_all_prior_material() -> None:
    authoring.check_disjoint(synthetic_smoke_cases(), authoring.exclusion_inventory())


def test_authoring_template_is_exportable_json() -> None:
    document = dict(authoring.AUTHORING_TEMPLATE)
    assert document["version"] == "conversation-v2-1"
    assert document["cases"] and "id" in document["cases"][0]
    json.dumps(document)
