"""The frozen long-context suites for evidence aggregation research.

Milestone 2 of Phase 06. The suites are original fictional claim/passage
pairs with long passages, authored for this phase and disjoint from the Phase
05 probes, the challenge suite, the retrieval fixtures and every prior
diagnostic. They are frozen before any comparison: labels, family
assignments, settings and the verifier checkpoint are hashed, and the test
split is scored exactly once.

Each family is one long passage with one supported, one contradicted and one
insufficient claim, so evaluation groups by article family. Mandatory
wrong-date and negation controls live in the test split; the gate requires
zero approvals on them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.conversation import ConversationError
from app.neural_ranking.settings import file_sha256, read_json
from app.retrieval.corpus import canonical_json
from app.verification import LABELS
from app.verification.pairs import normalize
from app.verification.settings import BENCHMARK_DIR as VERIFIER_BENCHMARK_DIR
from app.verification.settings import FIXTURE_DIR as VERIFIER_FIXTURE_DIR

BENCHMARK_DIR = Path(__file__).resolve().parents[4] / "benchmarks" / "conversation"
SETTINGS_PATH = BENCHMARK_DIR / "settings.json"
LONGCONTEXT_DIR = BENCHMARK_DIR / "longcontext"
SPLITS = ("calibration", "test")
MIN_PAIRS = 120
MIN_PER_LABEL = 40
REQUIRED_CATEGORIES = {
    "changed_date",
    "quantity",
    "wrong_subject",
    "missing_fact",
    "conflicting_qualifier",
    "mixed_clause",
}
MIN_MANDATORY_WRONG_DATE = 8
MIN_MANDATORY_NEGATION = 3


@dataclass(frozen=True)
class Case:
    """One labeled claim/passage pair with its family group."""

    case_id: str
    family: str
    label: str
    category: str
    passage: str
    claim: str
    rationale: str
    mandatory_wrong_date: bool = False
    mandatory_negation: bool = False

    @property
    def mandatory(self) -> bool:
        return self.mandatory_wrong_date or self.mandatory_negation


def load_cases(split: str) -> list[Case]:
    """Load and fully validate one frozen split."""
    if split not in SPLITS:
        raise ConversationError(f"unknown long-context split {split!r}")
    path = LONGCONTEXT_DIR / f"{split}.json"
    document = read_json(path)
    if document.get("version") != "conversation-longcontext-1" or document.get("split") != split:
        raise ConversationError(f"{path} is not a frozen long-context suite for {split}")
    cases: list[Case] = []
    for entry in document["cases"]:
        cases.append(
            Case(
                case_id=entry["id"],
                family=entry["family"],
                label=entry["label"],
                category=entry["category"],
                passage=entry["passage"],
                claim=entry["claim"],
                rationale=entry["rationale"],
                mandatory_wrong_date=bool(entry.get("mandatory_wrong_date", False)),
                mandatory_negation=bool(entry.get("mandatory_negation", False)),
            )
        )
    _validate(cases, split)
    return cases


def _validate(cases: list[Case], split: str) -> None:
    if len(cases) < MIN_PAIRS:
        raise ConversationError(f"{split} has {len(cases)} pairs; at least {MIN_PAIRS} required")
    counts = {label: sum(case.label == label for case in cases) for label in LABELS}
    if any(count < MIN_PER_LABEL for count in counts.values()):
        raise ConversationError(
            f"{split} is unbalanced: {counts}; at least {MIN_PER_LABEL} per label"
        )
    if any(not case.rationale.strip() for case in cases):
        raise ConversationError(f"{split} has a case without a rationale")
    if len({case.case_id for case in cases}) != len(cases):
        raise ConversationError(f"{split} has duplicate case IDs")
    categories: set[str] = set()
    families: dict[str, list[Case]] = {}
    passages: dict[str, set[str]] = {}
    for case in cases:
        categories.add(case.category)
        families.setdefault(case.family, []).append(case)
        passages.setdefault(case.family, set()).add(case.passage)
    if not REQUIRED_CATEGORIES <= categories:
        missing = sorted(REQUIRED_CATEGORIES - categories)
        raise ConversationError(f"{split} is missing categories: {missing}")
    for family, members in families.items():
        if {member.label for member in members} != set(LABELS):
            raise ConversationError(f"family {family} does not carry all three labels")
        if len(passages[family]) != 1:
            raise ConversationError(f"family {family} has more than one passage text")
    if split == "test":
        wrong_date = sum(case.mandatory_wrong_date for case in cases)
        negation = sum(case.mandatory_negation for case in cases)
        if wrong_date < MIN_MANDATORY_WRONG_DATE or negation < MIN_MANDATORY_NEGATION:
            raise ConversationError(
                "the test split needs mandatory wrong-date and negation controls"
            )
    _check_disjoint(cases)


_CALIBRATION_CACHE: list[Case] | None = None


def load_calibration_only_once() -> list[Case]:
    global _CALIBRATION_CACHE
    if _CALIBRATION_CACHE is None:
        _CALIBRATION_CACHE = load_cases("calibration")
    return _CALIBRATION_CACHE


def _excluded_texts() -> set[str]:
    """Probe and challenge claims and passages, normalized."""
    texts: set[str] = set()
    for path in (
        VERIFIER_FIXTURE_DIR / "probes.json",
        VERIFIER_BENCHMARK_DIR / "challenge.json",
    ):
        document = read_json(path)
        for case in document["cases"]:
            texts.add(normalize(case["claim"]))
            texts.add(normalize(case["passage"]))
    return texts


def _check_disjoint(cases: list[Case]) -> None:
    excluded = _excluded_texts()
    overlap = {
        case.case_id
        for case in cases
        if normalize(case.claim) in excluded or normalize(case.passage) in excluded
    }
    if overlap:
        raise ConversationError(f"cases overlap Phase 05 fixtures: {sorted(overlap)}")


def label_fingerprint(cases: list[Case]) -> dict[str, str]:
    """Hash labels and family assignments for the freeze manifest."""
    payload = {case.case_id: [case.family, case.label] for case in cases}
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return {"labels_sha256": digest}


def frozen_inputs(checkpoint_path: Path) -> dict[str, Any]:
    """Identities the freeze manifest records before the single test run."""

    def checkpoint_identity(path: Path) -> str:
        if path.is_dir():
            payload = {p.name: file_sha256(p) for p in sorted(path.iterdir()) if p.is_file()}
            return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        return file_sha256(path)

    return {
        "settings_sha256": file_sha256(SETTINGS_PATH),
        "calibration_sha256": file_sha256(LONGCONTEXT_DIR / "calibration.json"),
        "test_sha256": file_sha256(LONGCONTEXT_DIR / "test.json"),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_identity(checkpoint_path),
        **{
            f"{split}_{key}": value
            for split in SPLITS
            for key, value in label_fingerprint(load_cases(split)).items()
        },
    }


__all__ = [
    "BENCHMARK_DIR",
    "LONGCONTEXT_DIR",
    "SETTINGS_PATH",
    "Case",
    "frozen_inputs",
    "label_fingerprint",
    "load_cases",
]
