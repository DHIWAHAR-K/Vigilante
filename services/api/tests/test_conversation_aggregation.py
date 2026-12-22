"""Candidate selection and aggregation policy tests (Phase 06 milestone 3)."""

from __future__ import annotations

import pytest

from app.conversation.aggregation import (
    APPROVED_PAIR,
    UNAVAILABLE_PAIR,
    WITHHELD_PAIR,
    AggregationPolicy,
    SelectionPolicy,
    aggregate,
    gate_rows,
    meets_gate,
    overlap_score,
    passage_windows,
    select_candidates,
    select_threshold,
    supported_recall,
)
from app.verification import LABELS
from app.verification.policy import Scored

PASSAGE = (
    "The mill opened in 1853. It employed 260 hands. The wheel turned until 1872. "
    "A fire closed the top floors. The engine house is a museum."
)


def logits_for(label: str, strength: float = 6.0) -> Scored:
    return Scored(tuple(strength if other == label else 0.0 for other in LABELS))


def windows() -> list:
    return passage_windows(PASSAGE, SelectionPolicy())


def test_candidate_selection_is_bounded_and_deterministic() -> None:
    policy = SelectionPolicy(max_window_sentences=2, max_candidates=3)
    claim = "The mill opened in 1853."
    first = select_candidates(claim, windows(), policy)
    second = select_candidates(claim, windows(), policy)
    assert first == second
    assert len(first) == 3
    assert first[0].text.startswith("The mill opened in 1853")


def test_selection_ranks_by_claim_coverage() -> None:
    policy = SelectionPolicy(max_window_sentences=1, max_candidates=2)
    claim = "A fire closed the top floors."
    chosen = select_candidates(claim, passage_windows(PASSAGE, policy), policy)
    assert chosen[0].text == "A fire closed the top floors."


def test_overlap_score_covers_claim_tokens() -> None:
    assert overlap_score("the mill opened", "The mill opened in 1853.") == 1.0
    assert overlap_score("the mill opened", "It employed 260 hands.") == 0.0


def test_aggregate_approves_when_a_window_supports() -> None:
    policy = SelectionPolicy(max_candidates=4)
    chosen = select_candidates("The mill opened in 1853.", windows(), policy)
    scored = [
        logits_for("supported") if i == 0 else logits_for("insufficient")
        for i in range(len(chosen))
    ]
    decision = aggregate(scored, 1.0, 0.7)
    assert decision.decision == APPROVED_PAIR
    assert decision.window_index == 0


def test_explicit_contradiction_vetoes_support() -> None:
    policy = SelectionPolicy(max_candidates=4)
    chosen = select_candidates("The mill opened in 1853.", windows(), policy)
    scored = [
        logits_for("supported") if i == 0 else logits_for("insufficient")
        for i in range(len(chosen))
    ]
    scored[1] = logits_for("contradicted")
    decision = aggregate(scored, 1.0, 0.7)
    assert decision.decision == WITHHELD_PAIR
    assert decision.reason == "contradicted_veto"


def test_unavailable_window_is_not_insufficient() -> None:
    policy = SelectionPolicy(max_candidates=3)
    select_candidates("The mill opened in 1853.", windows(), policy)
    scored = [Scored(None, "no_model_output"), logits_for("supported"), logits_for("insufficient")]
    decision = aggregate(scored, 1.0, 0.7)
    assert decision.decision == UNAVAILABLE_PAIR
    assert decision.reason == "no_model_output"


def test_overlength_window_is_unavailable_not_insufficient() -> None:
    scored = [Scored(None, "overlength_evidence"), logits_for("insufficient")]
    decision = aggregate(scored, 1.0, 0.7)
    assert decision.decision == UNAVAILABLE_PAIR
    assert decision.reason == "overlength_evidence"


def test_no_support_resolves_to_insufficient() -> None:
    decision = aggregate([logits_for("insufficient"), logits_for("insufficient")], 1.0, 0.7)
    assert decision.decision == WITHHELD_PAIR
    assert decision.reason == "insufficient_evidence"


def test_below_threshold_support_is_withheld() -> None:
    decision = aggregate([logits_for("supported", 0.4)], 1.0, 0.99)
    assert decision.decision == WITHHELD_PAIR
    assert decision.reason == "below_support_threshold"


def test_empty_candidate_list_is_unavailable() -> None:
    decision = aggregate([], 1.0, 0.7)
    assert decision.decision == UNAVAILABLE_PAIR
    assert decision.reason == "no_candidate_windows"


def test_gate_rows_count_approvals_and_false_approvals() -> None:
    rows = [
        (type("D", (), {"decision": APPROVED_PAIR})(), "supported"),
        (type("D", (), {"decision": APPROVED_PAIR})(), "contradicted"),
        (type("D", (), {"decision": WITHHELD_PAIR})(), "supported"),
    ]
    counts = gate_rows(rows)
    assert counts["inputs"] == 3
    assert counts["approvals"] == 2
    assert counts["true_approvals"] == 1
    assert counts["false_approvals"] == 1
    assert counts["gold_supported"] == 2
    assert supported_recall(counts) == 0.5


def test_meets_gate_enforces_all_criteria() -> None:
    criteria = {
        "max_false_approval_rate": 0.05,
        "min_support_precision": 0.95,
        "min_approvals": 2,
    }
    passing = {
        "inputs": 10,
        "gold_supported": 4,
        "approvals": 2,
        "true_approvals": 2,
        "false_approvals": 0,
        "non_supported": 6,
        "unavailable": 0,
    }
    assert meets_gate(passing, criteria) == []
    failing = dict(passing, true_approvals=1, false_approvals=1)
    assert "support_precision" in meets_gate(failing, criteria)
    assert "min_approvals" in meets_gate(dict(passing, approvals=1), criteria)
    assert "false_approval_rate" in meets_gate(
        dict(passing, false_approvals=1, non_supported=6), criteria
    )


def test_select_threshold_takes_highest_feasible_recall() -> None:
    criteria = {
        "max_false_approval_rate": 0.05,
        "min_support_precision": 0.95,
        "min_approvals": 1,
    }

    def rows_for(threshold: float):
        # Below 0.8 both supporteds approve; at 0.8+ only one does, but a
        # false approval appears above 0.9.
        decisions = []
        for label, scored in (
            ("supported", logits_for("supported")),
            ("supported", logits_for("supported", 0.5)),
            ("contradicted", logits_for("insufficient")),
        ):
            from app.verification.policy import decide

            outcome = decide(scored, 1.0, threshold)
            decisions.append((type("D", (), {"decision": outcome.decision})(), label))
        return decisions

    grid = [(t, rows_for(t)) for t in (0.6, 0.8, 0.95)]
    threshold = select_threshold(grid, criteria)
    # All three thresholds are feasible with the same recall; ties take the
    # higher threshold, matching the Phase 05 gate convention.
    assert threshold == 0.95


def test_policy_records_carry_versions_and_threshold() -> None:
    policy = AggregationPolicy(SelectionPolicy(max_candidates=6), 0.71)
    record = policy.to_record()
    assert record["policy_version"] == "conversation-policy-1"
    assert record["threshold"] == 0.71
    assert record["max_candidates"] == 6
    assert record["alignment_version"] == "sentence-window-1"


def test_invalid_selection_policies_are_rejected() -> None:
    from app.verification import VerificationError

    with pytest.raises(VerificationError):
        SelectionPolicy(max_candidates=0)
    with pytest.raises(VerificationError):
        SelectionPolicy(max_window_sentences=9)
