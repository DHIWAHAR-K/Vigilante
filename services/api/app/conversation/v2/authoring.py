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
from app.conversation.longcontext import BENCHMARK_DIR, LONGCONTEXT_DIR
from app.conversation.v2 import V2_SUITE_VERSION
from app.neural_ranking.settings import read_json
from app.retrieval.corpus import canonical_json
from app.verification import LABELS
from app.verification.pairs import normalize
from app.verification.settings import BENCHMARK_DIR as VERIFIER_BENCHMARK_DIR
from app.verification.settings import FIXTURE_DIR as VERIFIER_FIXTURE_DIR

# Every prior source new v2 cases must stay disjoint from: the v1 pair
# suites, the Phase 05 diagnostics and the frozen conversational turn
# set with its questions (corrections r01, finding 1).
EXCLUSION_SOURCES = (
    LONGCONTEXT_DIR / "calibration.json",
    LONGCONTEXT_DIR / "test.json",
    VERIFIER_FIXTURE_DIR / "probes.json",
    VERIFIER_BENCHMARK_DIR / "challenge.json",
    BENCHMARK_DIR / "e2e" / "turns.json",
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


def cases_from_document(document: dict[str, Any], origin: str) -> list[V2Case]:
    """Validate and parse one authored v2 case document."""
    if document.get("version") != V2_SUITE_VERSION:
        raise ConversationError(f"{origin} is not a v2 authoring file")
    entries = document.get("cases")
    if not isinstance(entries, list) or not entries:
        raise ConversationError(f"{origin} carries no cases")
    cases = [parse_case(entry) for entry in entries]
    if len({case.case_id for case in cases}) != len(cases):
        raise ConversationError(f"{origin} has duplicate case IDs")
    return cases


def load_v2_cases(path: Path) -> list[V2Case]:
    """Load and structurally validate one authored v2 case file."""
    return cases_from_document(read_json(path), str(path))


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
        entries = document.get("cases")
        if entries is None and "turns" in document:
            entries = document["turns"]
        if not isinstance(entries, list):
            raise ConversationError(f"cannot establish disjointness: {source} is malformed")
        for entry in entries:
            case_ids.add(entry["id"])
            families.add(entry.get("family", ""))
            if "claim" in entry:
                texts.add(normalize(entry["claim"]))
                questions.add(normalize(entry["claim"]))
            if "passage" in entry:
                texts.add(normalize(entry["passage"]))
            if "question" in entry:
                questions.add(normalize(entry["question"]))
    families.discard("")
    return {"texts": texts, "families": families, "case_ids": case_ids, "questions": questions}


def check_disjoint(cases: Sequence[V2Case], inventory: dict[str, set[str]]) -> None:
    """Refuse any overlap with prior splits, families, questions or texts."""
    collisions: list[str] = []
    for case in cases:
        if case.case_id in inventory["case_ids"]:
            collisions.append(f"id:{case.case_id}")
        if case.family in inventory["families"]:
            collisions.append(f"family:{case.family}")
        if normalize(case.claim) in inventory["texts"]:
            collisions.append(f"claim:{case.case_id}")
        # Corrections r01, finding 1: claims equal to prior conversational
        # turn questions are collisions too.
        if normalize(case.claim) in inventory["questions"]:
            collisions.append(f"question:{case.case_id}")
        if normalize(case.passage) in inventory["texts"]:
            collisions.append(f"passage:{case.case_id}")
    if collisions:
        raise ConversationError(f"v2 cases overlap prior material: {sorted(collisions)}")


def check_partitions_disjoint(calibration: Sequence[V2Case], test: Sequence[V2Case]) -> None:
    """Corrections r01, finding 1: the calibration and test partitions
    never share IDs, families, claims or passages."""
    collisions: list[str] = []
    test_ids = {case.case_id for case in test}
    test_families = {case.family for case in test}
    test_claims = {normalize(case.claim) for case in test}
    test_passages = {normalize(case.passage) for case in test}
    for case in calibration:
        if case.case_id in test_ids:
            collisions.append(f"id:{case.case_id}")
        if case.family in test_families:
            collisions.append(f"family:{case.family}")
        if normalize(case.claim) in test_claims:
            collisions.append(f"claim:{case.case_id}")
        if normalize(case.passage) in test_passages:
            collisions.append(f"passage:{case.case_id}")
    if len(test_ids) != len(test) or len(test_claims) != len(test):
        collisions.append("duplicate-ids-or-claims-in-test")
    if collisions:
        raise ConversationError(f"calibration and test partitions overlap: {sorted(collisions)}")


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


def synthetic_calibration_cases() -> list[V2Case]:
    """The synthetic calibration bundle (corrections r01, finding 1).

    Original fictional fixtures for offline rehearsals only: no research
    claims, disjoint from every prior suite and from the test bundle.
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


def synthetic_test_cases() -> list[V2Case]:
    """The synthetic test bundle (corrections r01, finding 1).

    Separate families, IDs, passages and claims from the calibration
    bundle; original fictional fixtures, disjoint from prior material.
    """
    clock = (
        "The Maren clock tower was completed in 1887 with a mechanical "
        "movement. The mechanism struck the hour bell 96 times during the "
        "dedication ceremony. The tower keeper, Oskar Lindqvist, wound the "
        "movement weekly. A later inspection found the escapement was not "
        "replaced until 1921. The tower stopped in 1954."
    )
    garden = (
        "The Solvei Botanical Garden opened its glass pavilion in 1932. The "
        "pavilion housed 350 tropical species at its peak. The head gardener, "
        "Marta Voss, introduced nightly watering in 1936. The garden records "
        "do not mention any orchid collection. The pavilion was dismantled "
        "in 1960."
    )
    bridge = (
        "The Torvald road bridge opened in 1904 and carried two tram lines. "
        "The bridge was repainted in 1948 using 3000 liters of paint. The "
        "city engineer, Nils Halvorsen, signed the completion certificate. "
        "The ledger does not record any toll collection before 1910. The "
        "bridge closed to trams in 1951."
    )
    return [
        parse_case(
            {
                "id": "v2-smoke-clock-1",
                "family": "v2-smoke-clock",
                "label": "supported",
                "category": "quantity",
                "claim": (
                    "The Maren clock tower mechanism struck the hour bell "
                    "96 times during the dedication ceremony."
                ),
                "passage": clock,
                "rationale": "The passage states the strike count directly.",
                "evidence_start": clock.index("The mechanism struck"),
                "evidence_end": clock.index("during the dedication") + len("during the dedication"),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-clock-2",
                "family": "v2-smoke-clock",
                "label": "contradicted",
                "category": "changed_date",
                "claim": "The Maren clock tower was completed in 1897.",
                "passage": clock,
                "rationale": "The passage fixes the completion year at 1887, not 1897.",
                "evidence_start": clock.index("The Maren clock tower"),
                "evidence_end": clock.index("in 1887") + len("in 1887"),
                "mandatory_wrong_date": True,
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-clock-3",
                "family": "v2-smoke-clock",
                "label": "insufficient",
                "category": "missing_fact",
                "claim": "The Maren clock tower cost 40000 crowns to build.",
                "passage": clock,
                "rationale": "The passage never states a construction cost.",
                "evidence_start": clock.index("The Maren clock tower"),
                "evidence_end": clock.index("mechanical ") + len("mechanical "),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-garden-1",
                "family": "v2-smoke-garden",
                "label": "supported",
                "category": "quantity",
                "claim": "The Solvei pavilion housed 350 tropical species at its peak.",
                "passage": garden,
                "rationale": "The passage states the species count directly.",
                "evidence_start": garden.index("The pavilion housed"),
                "evidence_end": garden.index("at its peak.") + len("at its peak."),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-garden-2",
                "family": "v2-smoke-garden",
                "label": "contradicted",
                "category": "wrong_subject",
                "claim": "The Solvei glass pavilion housed 350 orchid species at its peak.",
                "passage": garden,
                "rationale": (
                    "The passage says 350 tropical species and that the records "
                    "do not mention any orchid collection."
                ),
                "evidence_start": garden.index("The garden records"),
                "evidence_end": garden.index("orchid collection.") + len("orchid collection."),
                "mandatory_negation": True,
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-garden-3",
                "family": "v2-smoke-garden",
                "label": "insufficient",
                "category": "missing_fact",
                "claim": "The Solvei garden charged admission from its opening day.",
                "passage": garden,
                "rationale": "The passage never mentions admission.",
                "evidence_start": garden.index("The Solvei Botanical"),
                "evidence_end": garden.index("in 1932.") + len("in 1932."),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-bridge-1",
                "family": "v2-smoke-bridge",
                "label": "supported",
                "category": "mixed_clause",
                "claim": ("The Torvald road bridge opened in 1904 and carried two tram lines."),
                "passage": bridge,
                "rationale": "Both clauses are stated in the passage.",
                "evidence_start": bridge.index("The Torvald road bridge"),
                "evidence_end": bridge.index("two tram lines.") + len("two tram lines."),
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-bridge-2",
                "family": "v2-smoke-bridge",
                "label": "contradicted",
                "category": "changed_date",
                "claim": "The Torvald bridge was repainted in 1958 using 3000 liters of paint.",
                "passage": bridge,
                "rationale": "The passage fixes the repainting year at 1948, not 1958.",
                "evidence_start": bridge.index("The bridge was repainted"),
                "evidence_end": bridge.index("in 1948") + len("in 1948"),
                "mandatory_wrong_date": True,
            }
        ),
        parse_case(
            {
                "id": "v2-smoke-bridge-3",
                "family": "v2-smoke-bridge",
                "label": "insufficient",
                "category": "missing_fact",
                "claim": "The Torvald bridge used steel imported from Sheffield.",
                "passage": bridge,
                "rationale": "The passage never states the origin of the steel.",
                "evidence_start": bridge.index("The Torvald road bridge"),
                "evidence_end": bridge.index("tram lines.") + len("tram lines."),
            }
        ),
    ]


def synthetic_smoke_cases() -> list[V2Case]:
    """Both synthetic bundles, calibration first; compatibility helper."""
    return synthetic_calibration_cases() + synthetic_test_cases()


__all__ = [
    "AUTHORING_TEMPLATE",
    "EXCLUSION_SOURCES",
    "SIGNOFF_KEYS",
    "V2Case",
    "cases_from_document",
    "check_disjoint",
    "check_partitions_disjoint",
    "digests_for_signoff",
    "exclusion_inventory",
    "label_balances",
    "load_v2_cases",
    "parse_case",
    "synthetic_calibration_cases",
    "synthetic_smoke_cases",
    "synthetic_test_cases",
    "validate_freeze_readiness",
    "verify_signoff",
]
