"""Candidate window selection and the evidence aggregation policy.

Milestone 3 of Phase 06. Selection is a bounded lexical ranking of windows
against the claim; aggregation turns one verifier decision per candidate
window into one pair decision under three rules:

- Explicit contradiction in any candidate window vetoes support, even when
  another window scores high. An isolated high-scoring sentence is never
  sufficient when neighboring context conflicts.
- Incomplete scoring (an overlong or failed window) is unavailable, not
  insufficient: a pair with an unavailable window never resolves to
  support or insufficient.
- Otherwise a pair is approved when some window approves at the threshold.

Premise/hypothesis direction is preserved: every window stays the premise and
the claim stays the hypothesis, exactly as in Phase 05. Thresholds are fitted
on the calibration split only; the Phase 05 threshold of 0.87 is never
inherited.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.conversation import ALIGNMENT_VERSION, CONVERSATION_POLICY_VERSION
from app.conversation.alignment import Window, split_sentences, windows_for_sentences
from app.verification import SUPPORTED, VerificationError
from app.verification.policy import APPROVED, UNAVAILABLE, WITHHELD, Scored, decide

_WORD = re.compile(r"\w+", re.UNICODE)

APPROVED_PAIR = "approved"
WITHHELD_PAIR = "withheld"
UNAVAILABLE_PAIR = "unavailable"

MIN_CANDIDATES = 1
MAX_CANDIDATES = 16
MIN_WINDOW_SENTENCES = 1
MAX_WINDOW_SENTENCES = 6
MIN_THRESHOLD = 0.5
MAX_THRESHOLD = 0.99


@dataclass(frozen=True)
class SelectionPolicy:
    """The bounded candidate selection: window size and candidate count."""

    max_window_sentences: int = 3
    max_window_code_points: int = 240
    max_candidates: int = 8

    def __post_init__(self) -> None:
        if not MIN_WINDOW_SENTENCES <= self.max_window_sentences <= MAX_WINDOW_SENTENCES:
            raise VerificationError("max_window_sentences is out of range")
        if not MIN_CANDIDATES <= self.max_candidates <= MAX_CANDIDATES:
            raise VerificationError("max_candidates is out of range")

    def to_record(self) -> dict[str, Any]:
        return {
            "alignment_version": ALIGNMENT_VERSION,
            "max_window_sentences": self.max_window_sentences,
            "max_window_code_points": self.max_window_code_points,
            "max_candidates": self.max_candidates,
        }


@dataclass(frozen=True)
class AggregationPolicy:
    """The complete selection and aggregation policy with its fitted threshold."""

    selection: SelectionPolicy
    threshold: float | None

    def to_record(self) -> dict[str, Any]:
        record = self.selection.to_record()
        record["threshold"] = self.threshold
        record["policy_version"] = CONVERSATION_POLICY_VERSION
        return record


@dataclass(frozen=True)
class PairDecision:
    """One aggregated decision for a claim against its candidate windows."""

    decision: str
    reason: str
    label: str | None = None
    score: float | None = None
    window_index: int | None = None
    candidate_count: int = 0


def overlap_score(claim: str, text: str) -> float:
    """Deterministic lexical coverage of claim tokens by the window text."""
    claim_tokens = set(token.casefold() for token in _WORD.findall(claim))
    if not claim_tokens:
        return 0.0
    window_tokens = set(token.casefold() for token in _WORD.findall(text))
    return len(claim_tokens & window_tokens) / len(claim_tokens)


def select_candidates(
    claim: str, windows: Sequence[Window], policy: SelectionPolicy
) -> list[Window]:
    """Rank windows by claim overlap, then take a bounded prefix.

    Ties break by sentence order so selection is deterministic. Candidate
    count is recorded by the caller.
    """
    ranked = sorted(
        windows,
        key=lambda window: (
            -overlap_score(claim, window.text),
            window.sentence_first,
            window.sentence_last,
        ),
    )
    return ranked[: policy.max_candidates]


def passage_windows(passage_text: str, policy: SelectionPolicy) -> list[Window]:
    """Build all windows for one passage under the selection policy."""
    sentences = split_sentences(passage_text)
    return windows_for_sentences(
        passage_id="",
        passage_start=0,
        sentences=sentences,
        passage_text=passage_text,
        max_sentences=policy.max_window_sentences,
        max_code_points=policy.max_window_code_points,
    )


def aggregate(
    scored_windows: Sequence[Scored], temperature: float, threshold: float | None
) -> PairDecision:
    """Aggregate per-window verifier output into one pair decision."""
    if not scored_windows:
        return PairDecision(UNAVAILABLE_PAIR, "no_candidate_windows")
    decisions = [decide(item, temperature, threshold) for item in scored_windows]
    contradicted = [d for d in decisions if d.reason == "contradicted"]
    if contradicted:
        return PairDecision(
            WITHHELD_PAIR, "contradicted_veto", contradicted[0].label, contradicted[0].score
        )
    # Overlength evidence is withheld by the verifier and model failures are
    # unavailable; both mean incomplete scoring and never read as
    # insufficient evidence.
    unavailable = [
        d for d in decisions if d.decision == UNAVAILABLE or d.reason == "overlength_evidence"
    ]
    if unavailable:
        return PairDecision(UNAVAILABLE_PAIR, unavailable[0].reason)
    approved = [d for d in decisions if d.decision == APPROVED]
    if approved:
        best = max(
            (d for d in decisions if d.decision == APPROVED),
            key=lambda d: d.score or 0.0,
        )
        index = next(i for i, d in enumerate(decisions) if d.decision == APPROVED and d is best)
        return PairDecision(APPROVED_PAIR, "supported_at_threshold", best.label, best.score, index)
    withheld_reasons = {d.reason for d in decisions if d.decision == WITHHELD}
    if "below_support_threshold" in withheld_reasons:
        reason = "below_support_threshold"
    elif withheld_reasons == {"support_gate_disabled"}:
        reason = "support_gate_disabled"
    else:
        reason = "insufficient_evidence"
    return PairDecision(WITHHELD_PAIR, reason)


def pair_is_approved(decision: PairDecision) -> bool:
    return decision.decision == APPROVED_PAIR


def gate_rows(
    rows: Sequence[tuple[PairDecision, str]],
) -> dict[str, int]:
    """Gate counts over aggregated pair decisions and gold labels."""
    counts = {
        "inputs": len(rows),
        "gold_supported": sum(gold == SUPPORTED for _, gold in rows),
        "approvals": 0,
        "true_approvals": 0,
        "unavailable": 0,
    }
    for decision, gold in rows:
        if decision.decision == UNAVAILABLE_PAIR:
            counts["unavailable"] += 1
        if decision.decision == APPROVED_PAIR:
            counts["approvals"] += 1
            counts["true_approvals"] += gold == SUPPORTED
    counts["false_approvals"] = counts["approvals"] - counts["true_approvals"]
    counts["non_supported"] = counts["inputs"] - counts["gold_supported"]
    return counts


def supported_recall(counts: dict[str, int]) -> float | None:
    if not counts["gold_supported"]:
        return None
    return counts["true_approvals"] / counts["gold_supported"]


def select_threshold(
    scored_by_threshold: Sequence[tuple[float, list[tuple[PairDecision, str]]]],
    criteria: dict[str, Any],
) -> float | None:
    """Highest supported recall among feasible thresholds on calibration only."""
    best: tuple[float, float] | None = None
    for threshold, rows in scored_by_threshold:
        counts = gate_rows(rows)
        failures = _meets(counts, criteria)
        if failures:
            continue
        recall = supported_recall(counts)
        if recall is None:
            continue
        candidate = (recall, threshold)
        if best is None or candidate > best:
            best = candidate
    return None if best is None else best[1]


def _meets(counts: dict[str, int], criteria: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if counts["approvals"] < int(criteria["min_approvals"]):
        failures.append("min_approvals")
    if not counts["non_supported"] or (
        counts["false_approvals"] / counts["non_supported"]
        > float(criteria["max_false_approval_rate"])
    ):
        failures.append("false_approval_rate")
    if not counts["approvals"] or (
        counts["true_approvals"] / counts["approvals"] < float(criteria["min_support_precision"])
    ):
        failures.append("support_precision")
    return failures


def meets_gate(counts: dict[str, int], criteria: dict[str, Any]) -> list[str]:
    """The full Phase 06 gate, including minimum approvals; failures listed."""
    return _meets(counts, criteria)


def approval_flags(decisions: Sequence[PairDecision]) -> list[int]:
    return [int(decision.decision == APPROVED_PAIR) for decision in decisions]


__all__ = [
    "AggregationPolicy",
    "PairDecision",
    "SelectionPolicy",
    "aggregate",
    "approval_flags",
    "gate_rows",
    "meets_gate",
    "overlap_score",
    "pair_is_approved",
    "passage_windows",
    "select_candidates",
    "select_threshold",
    "supported_recall",
    "APPROVED_PAIR",
    "UNAVAILABLE_PAIR",
    "WITHHELD_PAIR",
]
