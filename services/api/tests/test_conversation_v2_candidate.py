"""The offline candidate selection and its comparison with Phase 06."""

from __future__ import annotations

from app.conversation.aggregation import (
    SelectionPolicy,
    aggregate,
    passage_windows,
    select_candidates,
)
from app.conversation.v2.candidate import (
    claim_entities,
    claim_qualifiers,
    compare_with_phase06,
    has_conflict_marker,
    select_candidate_windows,
    window_features,
)
from app.verification.policy import Scored

POLICY = SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4)


def test_claim_entities_and_qualifiers_are_deterministic() -> None:
    claim = (
        "The Meridian Wind Observatory recorded a peak gust in March 1974 of "
        "168 kilometers per hour."
    )
    entities = claim_entities(claim)
    assert "meridian" in entities and "observatory" in entities
    qualifiers = claim_qualifiers(claim)
    assert "1974" in qualifiers and "168" in qualifiers and "march" in qualifiers
    assert claim_entities(claim) == entities
    assert claim_qualifiers(claim) == qualifiers


def test_conflict_markers_are_detected() -> None:
    assert has_conflict_marker("The mast was not calibrated before the storm.")
    assert has_conflict_marker("Production halted in 1904; however, the line continued.")
    assert not has_conflict_marker("The array recorded a peak gust in 1974.")


def test_changed_dates_prioritize_the_qualifier_window() -> None:
    """The classic failure mode: a claim with the wrong date must send the
    numeric qualifier window to the verifier first."""
    passage = (
        "The observatory commissioned its first coastal array in March 1968. "
        "The staff newsletter covered the opening ceremony in detail. "
        "A later annex described the instruments in plain language."
    )
    claim = "The observatory commissioned its first coastal array in March 1978."
    windows = passage_windows(passage, POLICY)
    selection = select_candidate_windows(claim, windows, POLICY)
    top = selection.selected[0]
    assert "1968" in top.text
    assert selection.roles[0] == "priority"
    features = window_features(claim, top.text)
    assert features.qualifier_hits > 0


def test_wrong_subject_prioritizes_entity_windows() -> None:
    passage = (
        "The Bellin lantern used a bronze frame for durability. The foundry "
        "cast each frame by hand. The catalogue never mentions silver anywhere."
    )
    claim = "The Bellin lantern used a silver frame."
    windows = passage_windows(passage, POLICY)
    selection = select_candidate_windows(claim, windows, POLICY)
    assert any("bronze" in window.text for window in selection.selected)
    assert any(role == "priority" for role in selection.roles)
    top_roles = dict(zip(selection.selected, selection.roles, strict=True))
    assert any("Bellin" in window.text and role == "priority" for window, role in top_roles.items())


def test_contradictory_qualifiers_reserve_the_conflict_window() -> None:
    passage = (
        "The northern transmitter broke down and never worked again. The "
        "southern transmitter carried all traffic until 1963. Records list "
        "eleven operators, and the log does not mention repairs."
    )
    claim = "Every transmitter at the station was operational throughout 1961."
    windows = passage_windows(passage, POLICY)
    selection = select_candidate_windows(claim, windows, POLICY)
    conflict_windows = [
        window
        for window, role in zip(selection.selected, selection.roles, strict=True)
        if role == "conflict_veto"
    ]
    assert conflict_windows and any("never" in window.text for window in conflict_windows)


def test_negation_windows_feed_the_veto() -> None:
    """A reserved conflict window must let the unchanged aggregation veto
    support, in the correct premise/hypothesis direction."""
    passage = (
        "The sensor mast was not calibrated before the 1974 storm. The report "
        "was signed by the director. The observatory closed in 2001."
    )
    claim = "The sensor mast was fully calibrated before the 1974 storm."
    windows = passage_windows(passage, POLICY)
    selection = select_candidate_windows(claim, windows, POLICY)
    assert any(has_conflict_marker(window.text) for window in selection.selected)
    # The unchanged aggregation turns a contradiction label into a veto.
    contradicted = Scored((0.0, 8.0, 0.0), None)
    decision = aggregate([contradicted], 1.0, 0.7)
    assert decision.decision == "withheld"
    assert decision.reason == "contradicted_veto"


def test_mixed_clauses_and_missing_facts_stay_bounded() -> None:
    passage = (
        "The northern transmitter failed in 1961. The southern transmitter "
        "carried all traffic until 1963. Records list eleven operators at the "
        "station. The log does not mention a third transmitter anywhere."
    )
    mixed = (
        "The northern transmitter failed in 1961 and the southern one carried all "
        "traffic until 1963."
    )
    missing = "The station's third transmitter was installed after 1963."
    for claim in (mixed, missing):
        windows = passage_windows(passage, POLICY)
        selection = select_candidate_windows(claim, windows, POLICY)
        assert len(selection.selected) <= POLICY.max_candidates
        assert selection.reasons["selected"] == len(selection.selected)


def test_missing_scores_mean_unavailable() -> None:
    """A failed window never reads as insufficient evidence."""
    decision = aggregate([Scored(None, reason="synthetic_fault")], 1.0, 0.7)
    assert decision.decision == "unavailable"
    assert decision.reason == "synthetic_fault"


def test_selection_is_deterministic_and_within_caps() -> None:
    passage = (
        "The array recorded a peak gust of 168 kilometers per hour in 1974. "
        "The director signed the report. The annex was added later. The "
        "observatory closed in 2001. No further storms were recorded."
    )
    claim = "The array recorded a peak gust of 168 kilometers per hour."
    windows = passage_windows(passage, POLICY)
    first = select_candidate_windows(claim, windows, POLICY)
    second = select_candidate_windows(claim, windows, POLICY)
    assert [window.text_sha256 for window in first.selected] == [
        window.text_sha256 for window in second.selected
    ]
    assert list(first.roles) == list(second.roles)
    assert len(first.selected) <= POLICY.max_candidates


def test_comparison_reports_both_policies_on_identical_inputs() -> None:
    passage = (
        "The Verro relay station opened with two transmitters in 1955. The "
        "northern transmitter failed in 1961, and the southern transmitter "
        "carried all traffic until 1963. Records list eleven operators, and "
        "the station log does not mention a third transmitter. The station "
        "closed in 1970 after a review."
    )
    claim = (
        "The northern transmitter failed in 1961 and the southern one carried all "
        "traffic until 1963."
    )
    windows = passage_windows(passage, POLICY)
    report = compare_with_phase06(claim, windows, POLICY)
    assert report["phase06"]["window_count"] == len(select_candidates(claim, windows, POLICY))
    assert report["candidate"]["window_count"] <= POLICY.max_candidates
    assert set(report["candidate"]["roles"]) <= {
        "priority",
        "conflict_veto",
        "adjacent_context",
        "fill",
    }
    assert "considered" in report["candidate"]["reasons"]


def test_unavailable_scores_never_approve_through_the_candidate() -> None:
    """An unverifiable claim stays unavailable under the candidate policy."""
    passage = (
        "Records list eleven operators. The log does not mention a third "
        "transmitter. The station closed in 1970 after a review."
    )
    claim = "The station's third transmitter was installed after 1963."
    windows = passage_windows(passage, POLICY)
    selection = select_candidate_windows(claim, windows, POLICY)
    scored = [Scored(None, reason="synthetic_fault") for _ in selection.selected]
    decision = aggregate(scored, 1.0, 0.7)
    assert decision.decision == "unavailable"
