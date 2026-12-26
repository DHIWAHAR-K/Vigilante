"""The offline v2 candidate selection over bounded sentence windows.

The candidate uses the existing bounded sentence windows unchanged —
same alignment, same caps, same offsets — and only changes which windows
are prioritized for verification:

1. The top-ranked window carrying a conflict marker reserves one slot
   before anything else, so contradictory evidence can never be crowded
   out of the cap (corrections r01, finding 3).
2. Windows containing claim entities (deterministic capitalized tokens
   that are not the claim's first word) and numeric or date qualifiers
   follow; changed dates and quantities are the classic failure modes.
   A window that is both a conflict and a priority hit serves both.
3. Remaining conflict windows are added within the cap.
4. Windows adjacent to an already selected window are retained as
   context.
5. Remaining windows fill by lexical overlap.

Everything is deterministic: sorting keys include sentence indices, and
identical inputs produce identical selections. The aggregation policy,
the premise/hypothesis (NLI) direction and the conflict veto are reused
unchanged from Phase 06; missing scores stay unavailable. This module
never runs a model and never changes live serving.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.conversation.aggregation import (
    SelectionPolicy,
    overlap_score,
    select_candidates,
)
from app.conversation.alignment import Window

_WORD = re.compile(r"\w+", re.UNICODE)

# Word-boundary markers of potential contradictions in evidence windows.
CONFLICT_MARKER_PATTERN = re.compile(
    r"\b(not|never|no longer|however|instead|rather|but|contradicts|denied)\b",
    re.IGNORECASE,
)

MONTHS = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "at",
        "before",
        "between",
        "during",
        "every",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "over",
        "per",
        "the",
        "their",
        "there",
        "this",
        "throughout",
        "to",
        "under",
        "until",
        "was",
        "were",
        "when",
        "with",
        "within",
    }
)


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text)


def claim_entities(claim: str) -> frozenset[str]:
    """Deterministic claim entities: capitalized tokens beyond the first
    word (proper nouns), excluding stopwords and sentence starts."""
    tokens = _tokens(claim)
    entities = set()
    for index, token in enumerate(tokens):
        if index == 0:
            continue
        if token[0].isupper() and token.casefold() not in _STOPWORDS:
            entities.add(token.casefold())
    return frozenset(entities)


def claim_qualifiers(claim: str) -> frozenset[str]:
    """Numeric and date qualifiers: tokens with digits or month names."""
    qualifiers = set()
    for token in _tokens(claim):
        folded = token.casefold()
        if any(character.isdigit() for character in token) or folded in MONTHS:
            qualifiers.add(folded)
    return frozenset(qualifiers)


def has_conflict_marker(text: str) -> bool:
    return CONFLICT_MARKER_PATTERN.search(text) is not None


@dataclass(frozen=True)
class WindowFeatures:
    """Deterministic features of one window against the claim."""

    entity_hits: int
    qualifier_hits: int
    overlap: float
    conflict: bool


def window_features(claim: str, window_text: str) -> WindowFeatures:
    entities = claim_entities(claim)
    qualifiers = claim_qualifiers(claim)
    folded = {token.casefold() for token in _tokens(window_text)}
    return WindowFeatures(
        entity_hits=len(entities & folded),
        qualifier_hits=len(qualifiers & folded),
        overlap=overlap_score(claim, window_text),
        conflict=has_conflict_marker(window_text),
    )


@dataclass(frozen=True)
class CandidateSelection:
    """The candidate's selected windows with per-window roles and reasons."""

    selected: tuple[Window, ...]
    roles: tuple[str, ...]
    features: tuple[WindowFeatures, ...]
    considered: int
    reasons: dict[str, int] = field(default_factory=dict)


def select_candidate_windows(
    claim: str, windows: Sequence[Window], policy: SelectionPolicy
) -> CandidateSelection:
    """Select bounded windows for verification, prioritized as documented.

    The fixed cap from the Phase 06 selection policy is never exceeded.
    """
    cap = policy.max_candidates
    features = [window_features(claim, window.text) for window in windows]
    order = sorted(
        range(len(windows)),
        key=lambda index: (
            -features[index].entity_hits,
            -features[index].qualifier_hits,
            -features[index].overlap,
            windows[index].sentence_first,
            windows[index].sentence_last,
        ),
    )
    selected: list[int] = []
    roles: dict[int, str] = {}

    def take(index: int, role: str) -> None:
        if len(selected) >= cap or index in roles:
            return
        selected.append(index)
        roles[index] = role

    # 1. Conflict reservation first (corrections r01, finding 3): the
    #    top-ranked conflict window claims one slot before any benign hit
    #    can fill the cap, so contradictory evidence can never be crowded
    #    out. Overlapping hits are reused later: a window that is both a
    #    conflict and a priority hit serves both purposes.
    for index in order:
        if features[index].conflict:
            take(index, "conflict_veto")
            break
    # 2. Priority: entity and qualifier windows, deterministically ranked.
    for index in order:
        if features[index].entity_hits or features[index].qualifier_hits:
            take(index, "priority")
    # 3. Remaining conflicts, within the cap.
    for index in order:
        if features[index].conflict:
            take(index, "conflict_veto")

    # 4. Adjacent context around already selected windows.
    def chosen_spans() -> set[tuple[int, int]]:
        return {(windows[index].sentence_first, windows[index].sentence_last) for index in selected}

    changed = True
    while changed and len(selected) < cap:
        changed = False
        spans = chosen_spans()
        for index in sorted(
            range(len(windows)),
            key=lambda i: (windows[i].sentence_first, windows[i].sentence_last),
        ):
            if index in roles:
                continue
            first, last = windows[index].sentence_first, windows[index].sentence_last
            if any(
                last == span_first - 1 or first == span_last + 1 for span_first, span_last in spans
            ):
                take(index, "adjacent_context")
                changed = True
                if len(selected) >= cap:
                    break
    # 5. Fill by overlap, ties by sentence order.
    for index in order:
        take(index, "fill")

    selected.sort(key=lambda index: (windows[index].sentence_first, windows[index].sentence_last))
    role_list = [roles[index] for index in selected]
    feature_list = [features[index] for index in selected]
    reasons: dict[str, int] = {}
    for role in role_list:
        reasons[role] = reasons.get(role, 0) + 1
    reasons["considered"] = len(windows)
    reasons["selected"] = len(selected)
    return CandidateSelection(
        selected=tuple(windows[index] for index in selected),
        roles=tuple(role_list),
        features=tuple(feature_list),
        considered=len(windows),
        reasons=reasons,
    )


def compare_with_phase06(
    claim: str, windows: Sequence[Window], policy: SelectionPolicy
) -> dict[str, Any]:
    """Run the unchanged Phase 06 selection and the candidate on the same
    windows; report both selections with roles and counts for offline
    comparison. No verifier or model is involved."""
    baseline = select_candidates(claim, windows, policy)
    candidate = select_candidate_windows(claim, windows, policy)
    baseline_ids = [window.text_sha256 for window in baseline]
    candidate_ids = [window.text_sha256 for window in candidate.selected]
    return {
        "phase06": {
            "windows": [window.to_record() for window in baseline],
            "window_count": len(baseline),
        },
        "candidate": {
            "windows": [window.to_record() for window in candidate.selected],
            "roles": list(candidate.roles),
            "window_count": len(candidate.selected),
            "reasons": dict(candidate.reasons),
        },
        "agreement": {
            "same_window_count": len(baseline) == len(candidate.selected),
            "identical_selection": baseline_ids == candidate_ids,
            "shared_windows": len(set(baseline_ids) & set(candidate_ids)),
        },
    }


__all__ = [
    "CandidateSelection",
    "WindowFeatures",
    "claim_entities",
    "claim_qualifiers",
    "compare_with_phase06",
    "has_conflict_marker",
    "select_candidate_windows",
    "window_features",
]
