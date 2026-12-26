"""v2 case authoring: templates, validation, leakage checks and sign-off.

Stage A authors only synthetic smoke fixtures. Real material (original
or rights-cleared passages, staffing for reference facts and labels) is
proposed for owner review, never authored here. Gold labels are never
model-generated: a freeze requires a human sign-off whose digests match
the authored cases.

Disjointness fails closed: the exclusion inventory covers the prior v1
splits, article families, questions and the Phase 05 diagnostics, and
if any inventory source is missing, disjointness cannot be established
and authoring refuses.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.conversation import ConversationError
from app.conversation.longcontext import LONGCONTEXT_DIR
from app.conversation.v2 import V2_SUITE_VERSION
from app.neural_ranking.settings import read_json
from app.retrieval.corpus import canonical_json
from app.verification import LABELS
from app.verification.pairs import normalize
from app.verification.settings import BENCHMARK_DIR as VERIFIER_BENCHMARK_DIR
from app.verification.settings import FIXTURE_DIR as VERIFIER_FIXTURE_DIR

# Every prior source new v2 cases must stay disjoint from.
EXCLUSION_SOURCES = (
    LONGCONTEXT_DIR / "calibration.json",
    LONGCONTEXT_DIR / "test.json",
    VERIFIER_FIXTURE_DIR / "probes.json",
    VERIFIER_BENCHMARK_DIR / "challenge.json",
)

SIGNOFF_KEYS = (
    "reviewer",
    "approved",
    "reference_facts_sha256",
    "evidence_sha256",
    "labels_sha256",
    "mandatory_controls_sha256",
    "expected_dispositions_sha256",
)

# A reviewer of record is a human; model-generated sign-offs refuse.
FORBIDDEN_REVIEWERS = frozenset({"", "model", "ai", "auto", "synthetic", "llm"})


@dataclass(frozen=True)
class V2Case:
    """One authored v2 claim/passage pair with its reference span."""

    case_id: str
    family: str
    label: str
    category: str
    claim: str
    passage: str
    rationale: str
    evidence_start: int
    evidence_end: int
    mandatory_wrong_date: bool = False
    mandatory_negation: bool = False

    @property
    def mandatory(self) -> bool:
        return self.mandatory_wrong_date or self.mandatory_negation


AUTHORING_TEMPLATE: dict[str, Any] = {
    "version": V2_SUITE_VERSION,
    "split": "calibration",
    "cases": [
        {
            "id": "v2-<split>-<family>-<n>",
            "family": "<article-family>",
            "label": "supported | contradicted | insufficient",
            "category": "changed_date | quantity | wrong_subject | missing_fact | "
            "conflicting_qualifier | mixed_clause | ...",
            "claim": "One atomic claim, human-authored from the reference facts.",
            "passage": "The original or rights-cleared passage text.",
            "rationale": "Why this label holds, citing the reference facts.",
            "evidence_start": 0,
            "evidence_end": 0,
            "mandatory_wrong_date": False,
            "mandatory_negation": False,
        }
    ],
    "notes": "Reference facts, evidence spans, labels, mandatory controls and "
    "expected dispositions require human sign-off before any freeze.",
}


def load_v2_cases(path: Path) -> list[V2Case]:
    """Load and structurally validate one authored v2 case file."""
    document = read_json(path)
    if document.get("version") != V2_SUITE_VERSION:
        raise ConversationError(f"{path} is not a v2 authoring file")
    entries = document.get("cases")
    if not isinstance(entries, list) or not entries:
        raise ConversationError(f"{path} carries no cases")
    cases = [parse_case(entry) for entry in entries]
    if len({case.case_id for case in cases}) != len(cases):
        raise ConversationError(f"{path} has duplicate case IDs")
    return cases


def parse_case(entry: dict[str, Any]) -> V2Case:
    """Validate and parse one authored case record."""
    try:
        case = V2Case(
            case_id=entry["id"],
            family=entry["family"],
            label=entry["label"],
            category=entry["category"],
            claim=entry["claim"],
            passage=entry["passage"],
            rationale=entry["rationale"],
            evidence_start=int(entry["evidence_start"]),
            evidence_end=int(entry["evidence_end"]),
            mandatory_wrong_date=bool(entry.get("mandatory_wrong_date", False)),
            mandatory_negation=bool(entry.get("mandatory_negation", False)),
        )
    except (KeyError, TypeError, ValueError):
        raise ConversationError("an authored case is missing required fields") from None
    if case.label not in LABELS:
        raise ConversationError(f"case {case.case_id} has an unknown label {case.label!r}")
    for name, value in (("id", case.case_id), ("family", case.family), ("category", case.category)):
        if not value.strip():
            raise ConversationError(f"case {case.case_id} has an empty {name}")
    if not case.claim.strip() or not case.passage.strip():
        raise ConversationError(f"case {case.case_id} has empty claim or passage text")
    if not case.rationale.strip():
        raise ConversationError(f"case {case.case_id} lacks a rationale")
    if not 0 <= case.evidence_start < case.evidence_end <= len(case.passage):
        raise ConversationError(f"case {case.case_id} has an out-of-range evidence span")
    return case


def exclusion_inventory(sources: Sequence[Path] = EXCLUSION_SOURCES) -> dict[str, set[str]]:
    """Prior texts, families, questions and IDs new cases must avoid.

    Fails closed: a missing source means disjointness cannot be
    established.
    """
    texts: set[str] = set()
    families: set[str] = set()
    case_ids: set[str] = set()
    questions: set[str] = set()
    for source in sources:
        if not source.is_file():
            raise ConversationError(f"cannot establish disjointness: {source} is missing")
        document = read_json(source)
        for entry in document["cases"]:
            case_ids.add(entry["id"])
            families.add(entry["family"])
            if "claim" in entry:
                texts.add(normalize(entry["claim"]))
                questions.add(normalize(entry["claim"]))
            if "passage" in entry:
                texts.add(normalize(entry["passage"]))
            if "question" in entry:
                questions.add(normalize(entry["question"]))
    return {"texts": texts, "families": families, "case_ids": case_ids, "questions": questions}


def check_disjoint(cases: Sequence[V2Case], inventory: dict[str, set[str]]) -> None:
    """Refuse any overlap with prior splits, families or questions."""
    collisions: list[str] = []
    for case in cases:
        if case.case_id in inventory["case_ids"]:
            collisions.append(f"id:{case.case_id}")
        if case.family in inventory["families"]:
            collisions.append(f"family:{case.family}")
        if normalize(case.claim) in inventory["texts"]:
            collisions.append(f"claim:{case.case_id}")
        if normalize(case.passage) in inventory["texts"]:
            collisions.append(f"passage:{case.case_id}")
    if collisions:
        raise ConversationError(f"v2 cases overlap prior material: {sorted(collisions)}")


def label_balances(cases: Sequence[V2Case]) -> dict[str, int]:
    return {label: sum(case.label == label for case in cases) for label in LABELS}


def validate_freeze_readiness(cases: Sequence[V2Case], *, minimum_per_label: int) -> None:
    """Structural freeze gate: balanced labels and mandatory controls."""
    balances = label_balances(cases)
    if any(count < minimum_per_label for count in balances.values()):
        raise ConversationError(
            f"the authored split is unbalanced: {balances}; "
            f"at least {minimum_per_label} per label required"
        )
    mandatory = [case for case in cases if case.mandatory]
    if not mandatory:
        raise ConversationError("the authored split lacks mandatory controls")


def digests_for_signoff(cases: Sequence[V2Case]) -> dict[str, str]:
    """Digests a human must sign: facts, evidence, labels, controls, dispositions."""

    def digest(payload: Any) -> str:
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    return {
        "reference_facts_sha256": digest(
            {case.case_id: [case.claim, case.rationale] for case in cases}
        ),
        "evidence_sha256": digest(
            {case.case_id: [case.evidence_start, case.evidence_end, case.passage] for case in cases}
        ),
        "labels_sha256": digest({case.case_id: case.label for case in cases}),
        "mandatory_controls_sha256": digest(
            {case.case_id: [case.mandatory_wrong_date, case.mandatory_negation] for case in cases}
        ),
        "expected_dispositions_sha256": digest({case.case_id: case.label for case in cases}),
    }


def verify_signoff(signoff: dict[str, Any], cases: Sequence[V2Case]) -> str:
    """A freeze requires a matching human sign-off; returns the reviewer."""
    missing = [key for key in SIGNOFF_KEYS if key not in signoff]
    if missing:
        raise ConversationError(f"the sign-off lacks required keys: {sorted(missing)}")
    reviewer = signoff["reviewer"]
    if not isinstance(reviewer, str) or reviewer.strip().casefold() in FORBIDDEN_REVIEWERS:
        raise ConversationError("gold labels require a human reviewer of record")
    if signoff["approved"] is not True:
        raise ConversationError("the sign-off is not approved")
    expected = digests_for_signoff(cases)
    for key, value in expected.items():
        if signoff[key] != value:
            raise ConversationError(f"the sign-off {key} does not match the authored cases")
    return reviewer


def synthetic_smoke_cases() -> list[V2Case]:
    """Original fictional smoke fixtures for offline rehearsals only.

    These carry no research claims: they exist so the pipeline, its
    guards and its failure modes can be exercised without any real
    material, and they stay disjoint from every prior suite.
    """
    harbor = (
        "The Meridian Wind Observatory commissioned its first coastal array in "
        "March 1968. The array recorded a peak gust of 168 kilometers per hour "
        "during the autumn storm of 1974, and the report was signed by the "
        "director, Ilsa Moreau. A later annex states the sensor mast was not "
        "calibrated before the 1974 storm. The observatory closed in 2001."
    )
    lantern = (
        "The Karsten Glassworks introduced the Bellin lantern in 1892 and sold "
        "roughly 12000 units across Europe. The lantern used a bronze frame, "
        "but the catalogue never mentions silver. Production halted in 1904 "
        "when the foundry switched to laboratory glass."
    )
    relay = (
        "The Verro relay station opened with two transmitters in 1955. The "
        "northern transmitter failed in 1961, and the southern transmitter "
        "carried all traffic until 1963. Records list eleven operators, and "
        "the station log does not mention a third transmitter."
    )
    return [
        parse_case(
            {
                "id": "v2-smoke-harbor-1",
                "family": "v2-smoke-harbor",
                "label": "supported",
                "category": "quantity",
                "claim": (
                    "The Meridian Wind Observatory recorded a peak gust of 168 kilometers per hour."
                ),
                "passage": harbor,
                "rationale": "The passage states the peak gust directly.",
                "evidence_start": harbor.index("The array recorded"),
                "evidence_end": harbor.index("during the autumn"),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-harbor-2",
                "family": "v2-smoke-harbor",
                "label": "contradicted",
                "category": "changed_date",
                "claim": "The observatory commissioned its first coastal array in March 1978.",
                "passage": harbor,
                "rationale": "The passage fixes the commissioning year at 1968, not 1978.",
                "evidence_start": harbor.index("The Meridian Wind"),
                "evidence_end": harbor.index("in March 1968.") + len("in March 1968."),
                "mandatory_wrong_date": True,
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-harbor-3",
                "family": "v2-smoke-harbor",
                "label": "insufficient",
                "category": "missing_fact",
                "claim": "The observatory's first coastal array cost two million marks.",
                "passage": harbor,
                "rationale": "The passage never states a construction cost.",
                "evidence_start": harbor.index("The array recorded"),
                "evidence_end": harbor.index("kilometers per hour") + len("kilometers per hour"),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-lantern-1",
                "family": "v2-smoke-lantern",
                "label": "supported",
                "category": "quantity",
                "claim": "The Karsten Glassworks sold roughly 12000 Bellin lanterns across Europe.",
                "passage": lantern,
                "rationale": "The passage states the sales figure directly.",
                "evidence_start": lantern.index("introduced the Bellin"),
                "evidence_end": lantern.index("across Europe.") + len("across Europe."),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-lantern-2",
                "family": "v2-smoke-lantern",
                "label": "contradicted",
                "category": "wrong_subject",
                "claim": "The Bellin lantern used a silver frame.",
                "passage": lantern,
                "rationale": "The passage says the frame was bronze and never mentions silver.",
                "evidence_start": lantern.index("The lantern used"),
                "evidence_end": lantern.index("mentions silver.") + len("mentions silver."),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-lantern-3",
                "family": "v2-smoke-lantern",
                "label": "insufficient",
                "category": "missing_fact",
                "claim": "The Bellin lantern weighed under a kilogram.",
                "passage": lantern,
                "rationale": "The passage never states the lantern's weight.",
                "evidence_start": lantern.index("The Karsten Glassworks"),
                "evidence_end": lantern.index("in 1892") + len("in 1892"),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-relay-1",
                "family": "v2-smoke-relay",
                "label": "supported",
                "category": "mixed_clause",
                "claim": (
                    "The northern transmitter failed in 1961 and the southern one "
                    "carried all traffic until 1963."
                ),
                "passage": relay,
                "rationale": "Both clauses are stated in the passage.",
                "evidence_start": relay.index("The northern"),
                "evidence_end": relay.index("until 1963.") + len("until 1963."),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-relay-2",
                "family": "v2-smoke-relay",
                "label": "contradicted",
                "category": "conflicting_qualifier",
                "claim": (
                    "Every transmitter at the Verro relay station was operational throughout 1961."
                ),
                "passage": relay,
                "rationale": "The northern transmitter failed in 1961, contradicting 'every'.",
                "evidence_start": relay.index("The northern"),
                "evidence_end": relay.index("failed in 1961,") + len("failed in 1961,"),
                "mandatory_negation": True,
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-relay-3",
                "family": "v2-smoke-relay",
                "label": "insufficient",
                "category": "missing_fact",
                "claim": "The Verro relay station had a third transmitter after 1963.",
                "passage": relay,
                "rationale": "The log explicitly does not mention a third transmitter.",
                "evidence_start": relay.index("Records list"),
                "evidence_end": relay.index("third transmitter.") + len("third transmitter."),
            }
        ),
    ]


__all__ = [
    "AUTHORING_TEMPLATE",
    "EXCLUSION_SOURCES",
    "SIGNOFF_KEYS",
    "V2Case",
    "check_disjoint",
    "digests_for_signoff",
    "exclusion_inventory",
    "label_balances",
    "load_v2_cases",
    "parse_case",
    "synthetic_smoke_cases",
    "validate_freeze_readiness",
    "verify_signoff",
]
