"""Probabilities and the support gate, kept separate from each other.

Raw class probabilities describe the model. The decision describes what the
application is allowed to show. A score is the calibrated probability of the
returned label; it is not a probability that the claim is true.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.verification import LABELS, SUPPORTED, VerificationError

APPROVED = "approved"
WITHHELD = "withheld"
UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Scored:
    """Model output for one pair: logits in ``LABELS`` order, or a reason."""

    logits: tuple[float, ...] | None
    reason: str | None = None


@dataclass(frozen=True)
class Decision:
    decision: str
    reason: str
    label: str | None = None
    score: float | None = None


def softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Temperature-scaled softmax that rejects nonfinite or misshapen logits."""
    if len(logits) != len(LABELS) or not all(math.isfinite(value) for value in logits):
        raise VerificationError("logits are nonfinite or have the wrong shape")
    if not math.isfinite(temperature) or temperature <= 0:
        raise VerificationError("temperature must be finite and positive")
    scaled = [value / temperature for value in logits]
    top = max(scaled)
    weights = [math.exp(value - top) for value in scaled]
    total = sum(weights)
    return tuple(weight / total for weight in weights)


def predicted(probabilities: Sequence[float]) -> str:
    """Argmax label; an exact tie never resolves to support."""
    best = max(probabilities)
    tied = [label for label, value in zip(LABELS, probabilities, strict=True) if value == best]
    return tied[-1]


def decide(scored: Scored, temperature: float, threshold: float | None) -> Decision:
    """Apply the gate. ``threshold=None`` means support badges are disabled."""
    if scored.logits is None:
        reason = scored.reason or "no_model_output"
        kind = WITHHELD if reason == "overlength_evidence" else UNAVAILABLE
        return Decision(kind, reason)
    try:
        probabilities = softmax(scored.logits, temperature)
    except VerificationError:
        return Decision(UNAVAILABLE, "invalid_model_output")
    label = predicted(probabilities)
    score = probabilities[LABELS.index(label)]
    if label != SUPPORTED:
        reason = "contradicted" if label == "contradicted" else "insufficient_evidence"
        return Decision(WITHHELD, reason, label, score)
    if threshold is None:
        return Decision(WITHHELD, "support_gate_disabled", label, score)
    if score < threshold:
        return Decision(WITHHELD, "below_support_threshold", label, score)
    return Decision(APPROVED, "supported_at_threshold", label, score)
