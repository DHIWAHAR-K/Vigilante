"""Scalar temperature scaling and the deterministic support-gate search."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.verification import LABELS, SUPPORTED, VerificationError
from app.verification.policy import APPROVED, Scored, decide, softmax

_LOG_BOUNDS = (math.log(0.05), math.log(20.0))


def negative_log_likelihood(
    rows: Sequence[tuple[Sequence[float], str]], temperature: float
) -> float:
    total = 0.0
    for logits, label in rows:
        probability = softmax(logits, temperature)[LABELS.index(label)]
        total -= math.log(max(probability, 1e-12))
    return total / len(rows)


def fit_temperature(rows: Sequence[tuple[Sequence[float], str]]) -> float:
    """Golden-section search over log temperature (the NLL is unimodal)."""
    if not rows:
        raise VerificationError("calibration needs at least one scored pair")
    low, high = _LOG_BOUNDS
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(80):
        left, right = high - ratio * (high - low), low + ratio * (high - low)
        if negative_log_likelihood(rows, math.exp(left)) <= negative_log_likelihood(
            rows, math.exp(right)
        ):
            high = right
        else:
            low = left
    return math.exp((low + high) / 2)


@dataclass(frozen=True)
class GateCriteria:
    max_false_approval_rate: float
    min_support_precision: float
    min_approvals: int


def gate_counts(
    rows: Sequence[tuple[Scored, str]], temperature: float, threshold: float | None
) -> dict[str, int]:
    """Count approvals over every input, including overlength and failed pairs."""
    approvals = true_approvals = supports = 0
    for scored, gold in rows:
        supports += gold == SUPPORTED
        if decide(scored, temperature, threshold).decision == APPROVED:
            approvals += 1
            true_approvals += gold == SUPPORTED
    return {
        "inputs": len(rows),
        "gold_supported": supports,
        "approvals": approvals,
        "true_approvals": true_approvals,
        "false_approvals": approvals - true_approvals,
        "non_supported": len(rows) - supports,
    }


def meets(counts: dict[str, int], criteria: GateCriteria) -> list[str]:
    """Return the unmet criteria; an undefined ratio never passes."""
    failures = []
    if counts["approvals"] < criteria.min_approvals:
        failures.append("min_approvals")
    if not counts["non_supported"] or (
        counts["false_approvals"] / counts["non_supported"] > criteria.max_false_approval_rate
    ):
        failures.append("false_approval_rate")
    if not counts["approvals"] or (
        counts["true_approvals"] / counts["approvals"] < criteria.min_support_precision
    ):
        failures.append("support_precision")
    return failures


def select_threshold(
    rows: Sequence[tuple[Scored, str]], temperature: float, criteria: GateCriteria
) -> float | None:
    """Highest supported recall among feasible thresholds; ties take the higher one."""
    best: tuple[int, float] | None = None
    for step in range(50, 100):
        threshold = step / 100
        counts = gate_counts(rows, temperature, threshold)
        if meets(counts, criteria):
            continue
        candidate = (counts["true_approvals"], threshold)
        if best is None or candidate > best:
            best = candidate
    return None if best is None else best[1]
