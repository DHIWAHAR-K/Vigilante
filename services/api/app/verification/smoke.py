"""Offline end-to-end check over authored fixtures with an explicit fake model."""

from __future__ import annotations

from typing import Any

from app.verification import LABELS, VerificationError
from app.verification.calibration import GateCriteria, fit_temperature, select_threshold
from app.verification.experiment import CHALLENGE, PROBES, case_pairs, load_cases
from app.verification.metrics import evaluate
from app.verification.models import FakeModel, LexicalControl
from app.verification.pairs import normalize
from app.verification.policy import Scored


def check_fixtures() -> dict[str, Any]:
    """The frozen suites must be balanced, rationalized and family-disjoint."""
    probes, challenge = load_cases(PROBES), load_cases(CHALLENGE)
    for cases, minimum in ((probes, 16), (challenge, 60)):
        counts = {label: sum(c["label"] == label for c in cases) for label in LABELS}
        if len(cases) < minimum or len(set(counts.values())) != 1:
            raise VerificationError(f"fixture suite is too small or unbalanced: {counts}")
        if any(not c["rationale"].strip() for c in cases):
            raise VerificationError("every fixture case needs a rationale")
        if len({c["id"] for c in cases}) != len(cases):
            raise VerificationError("fixture case IDs repeat")
    for field in ("family", "passage"):
        if {normalize(c[field]) for c in probes} & {normalize(c[field]) for c in challenge}:
            raise VerificationError(f"probe and challenge {field} values overlap")
    return {"probe_pairs": len(probes), "challenge_pairs": len(challenge)}


def run_smoke() -> dict[str, Any]:
    report: dict[str, Any] = {"model": "fake-test-only", **check_fixtures()}
    pairs = case_pairs(load_cases(PROBES))
    logits = {label: tuple(6.0 if label == other else 0.0 for other in LABELS) for label in LABELS}
    model = FakeModel({p.claim: Scored(logits[str(p.label)]) for p in pairs})
    scored = model.score(pairs)
    gold = [str(p.label) for p in pairs]
    temperature = fit_temperature(
        [(s.logits, g) for s, g in zip(scored, gold, strict=True) if s.logits is not None]
    )
    threshold = select_threshold(
        list(zip(scored, gold, strict=True)), temperature, GateCriteria(0.05, 0.95, 4)
    )
    metrics = evaluate(scored, gold, [p.group for p in pairs], temperature, threshold)
    if threshold is None or metrics["macro_f1"] != 1.0:
        raise VerificationError("fake end-to-end run did not reproduce its declared labels")
    lexical = LexicalControl().score(pairs)
    report["lexical_control_macro_f1_on_probes"] = evaluate(
        lexical, gold, [p.group for p in pairs], 1.0, None
    )["macro_f1"]
    return report
