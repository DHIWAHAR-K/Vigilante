"""Frozen long-context suite rules (Phase 06 milestone 2)."""

from __future__ import annotations

import pytest

from app.conversation import ConversationError
from app.conversation.longcontext import (
    Case,
    frozen_inputs,
    label_fingerprint,
    load_cases,
)


def test_both_splits_meet_the_size_and_balance_rules() -> None:
    for split in ("calibration", "test"):
        cases = load_cases(split)
        assert len(cases) >= 120
        counts = {
            label: sum(case.label == label for case in cases)
            for label in ("supported", "contradicted", "insufficient")
        }
        assert all(count >= 40 for count in counts.values())


def test_families_group_one_passage_with_all_three_labels() -> None:
    for split in ("calibration", "test"):
        cases = load_cases(split)
        families: dict[str, list[Case]] = {}
        for case in cases:
            families.setdefault(case.family, []).append(case)
        for members in families.values():
            assert len({member.label for member in members}) == 3
            assert len({member.passage for member in members}) == 1


def test_categories_cover_the_required_failure_modes() -> None:
    required = {
        "changed_date",
        "quantity",
        "wrong_subject",
        "missing_fact",
        "conflicting_qualifier",
        "mixed_clause",
    }
    for split in ("calibration", "test"):
        categories = {case.category for case in load_cases(split)}
        assert required <= categories


def test_test_split_carries_mandatory_controls() -> None:
    cases = load_cases("test")
    assert sum(case.mandatory_wrong_date for case in cases) >= 8
    assert sum(case.mandatory_negation for case in cases) >= 3
    calibration = load_cases("calibration")
    assert not any(case.mandatory for case in calibration)


def test_suites_are_disjoint_from_phase05_fixtures() -> None:
    excluded = set()
    from app.neural_ranking.settings import read_json
    from app.verification.pairs import normalize
    from app.verification.settings import BENCHMARK_DIR, FIXTURE_DIR

    for path in (FIXTURE_DIR / "probes.json", BENCHMARK_DIR / "challenge.json"):
        for case in read_json(path)["cases"]:
            excluded.add(normalize(case["claim"]))
            excluded.add(normalize(case["passage"]))
    for split in ("calibration", "test"):
        for case in load_cases(split):
            assert normalize(case.claim) not in excluded
            assert normalize(case.passage) not in excluded


def test_splits_share_no_passage_text() -> None:
    calibration = {case.passage for case in load_cases("calibration")}
    test = {case.passage for case in load_cases("test")}
    assert not calibration & test


def test_malformed_split_is_rejected() -> None:
    with pytest.raises(ConversationError):
        load_cases("development")


def test_label_fingerprint_is_stable_and_input_sensitive() -> None:
    cases = load_cases("calibration")
    first = label_fingerprint(cases)
    assert first == label_fingerprint(load_cases("calibration"))
    swapped = list(cases)
    swapped[0] = Case(
        case_id=cases[0].case_id,
        family=cases[0].family,
        label="contradicted",
        category=cases[0].category,
        passage=cases[0].passage,
        claim=cases[0].claim,
        rationale=cases[0].rationale,
    )
    assert label_fingerprint(swapped) != first


def test_frozen_inputs_hash_settings_suites_and_checkpoint(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "weights.safetensors").write_bytes(b"stub")
    inputs = frozen_inputs(checkpoint)
    assert inputs["settings_sha256"]
    assert inputs["calibration_sha256"] != inputs["test_sha256"]
    assert inputs["calibration_labels_sha256"] != inputs["test_labels_sha256"]
    assert inputs["checkpoint_sha256"]
