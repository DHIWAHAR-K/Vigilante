"""Classification, calibration and approval metrics with explicit denominators.

Undefined ratios are ``None`` (reported as N/A), never perfect. Pairs without a
model output (overlength or failed) stay in every end-to-end denominator.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

from app.verification import CONTRADICTED, INSUFFICIENT, LABELS, SUPPORTED
from app.verification.policy import APPROVED, UNAVAILABLE, Scored, decide, predicted, softmax

ECE_BINS = 10
NO_OUTPUT = "no_output"


def ratio(numerator: int, denominator: int) -> dict[str, Any]:
    """A proportion with counts and a 95% Wilson interval."""
    if denominator == 0:
        return {"value": None, "count": numerator, "total": 0, "interval": None}
    z = 1.959963984540054
    p = numerator / denominator
    center = (p + z * z / (2 * denominator)) / (1 + z * z / denominator)
    half = (
        z
        * math.sqrt(p * (1 - p) / denominator + z * z / (4 * denominator * denominator))
        / (1 + z * z / denominator)
    )
    return {
        "value": p,
        "count": numerator,
        "total": denominator,
        "interval": [max(0.0, center - half), min(1.0, center + half)],
    }


def _f1(gold: Sequence[str], predictions: Sequence[str], label: str) -> float | None:
    hits = sum(g == label and p == label for g, p in zip(gold, predictions, strict=True))
    actual = sum(g == label for g in gold)
    claimed = sum(p == label for p in predictions)
    if actual + claimed == 0:
        return None
    return 2 * hits / (actual + claimed)


def macro_f1(gold: Sequence[str], predictions: Sequence[str]) -> float:
    """Unweighted mean over the three classes; an absent class counts as zero."""
    return sum(_f1(gold, predictions, label) or 0.0 for label in LABELS) / len(LABELS)


def predictions_for(scored: Sequence[Scored], temperature: float = 1.0) -> list[str]:
    return [
        NO_OUTPUT if item.logits is None else predicted(softmax(item.logits, temperature))
        for item in scored
    ]


def _bootstrap_macro_f1(
    gold: Sequence[str], predictions: Sequence[str], groups: Sequence[str], samples: int
) -> list[float] | None:
    """Cluster bootstrap over groups, because pairs within a family are related."""
    members: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    clusters = list(members.values())
    if len(clusters) < 2:
        return None
    rng = random.Random(42)
    values = []
    for _ in range(samples):
        chosen = [i for cluster in rng.choices(clusters, k=len(clusters)) for i in cluster]
        values.append(macro_f1([gold[i] for i in chosen], [predictions[i] for i in chosen]))
    values.sort()
    return [values[int(0.025 * (samples - 1))], values[int(0.975 * (samples - 1))]]


def evaluate(
    scored: Sequence[Scored],
    gold: Sequence[str],
    groups: Sequence[str],
    temperature: float,
    threshold: float | None,
    bootstrap_samples: int = 500,
) -> dict[str, Any]:
    predictions = predictions_for(scored, temperature)
    total = len(gold)
    decisions = [decide(item, temperature, threshold) for item in scored]
    approved = [d.decision == APPROVED for d in decisions]
    true_approvals = sum(a and g == SUPPORTED for a, g in zip(approved, gold, strict=True))
    approvals = sum(approved)
    supports = sum(g == SUPPORTED for g in gold)

    def false_approvals(label: str) -> dict[str, Any]:
        return ratio(
            sum(a and g == label for a, g in zip(approved, gold, strict=True)),
            sum(g == label for g in gold),
        )

    per_class = {}
    for label in LABELS:
        hits = sum(g == label and p == label for g, p in zip(gold, predictions, strict=True))
        per_class[label] = {
            "precision": ratio(hits, sum(p == label for p in predictions)),
            "recall": ratio(hits, sum(g == label for g in gold)),
            "f1": _f1(gold, predictions, label),
        }

    bins = [{"count": 0, "confidence": 0.0, "correct": 0} for _ in range(ECE_BINS)]
    log_loss = 0.0
    measured = 0
    for item, label in zip(scored, gold, strict=True):
        if item.logits is None:
            continue
        probabilities = softmax(item.logits, temperature)
        confidence = max(probabilities)
        cell = bins[min(int(confidence * ECE_BINS), ECE_BINS - 1)]
        cell["count"] += 1
        cell["confidence"] += confidence
        cell["correct"] += predicted(probabilities) == label
        log_loss -= math.log(max(probabilities[LABELS.index(label)], 1e-12))
        measured += 1
    ece = (
        sum(abs(cell["correct"] - cell["confidence"]) for cell in bins) / measured
        if measured
        else None
    )
    return {
        "pairs": total,
        "gold_counts": {label: sum(g == label for g in gold) for label in LABELS},
        "per_class": per_class,
        "macro_f1": macro_f1(gold, predictions),
        "macro_f1_interval": _bootstrap_macro_f1(gold, predictions, groups, bootstrap_samples),
        "confusion": {
            actual: {
                predicted_label: sum(
                    g == actual and p == predicted_label
                    for g, p in zip(gold, predictions, strict=True)
                )
                for predicted_label in (*LABELS, NO_OUTPUT)
            }
            for actual in LABELS
        },
        "ece": ece,
        "ece_bins": ECE_BINS,
        "log_loss": log_loss / measured if measured else None,
        "scored_pairs": measured,
        "no_output": ratio(total - measured, total),
        "unavailable": ratio(sum(d.decision == UNAVAILABLE for d in decisions), total),
        "overlength": ratio(sum(d.reason == "overlength_evidence" for d in decisions), total),
        "support_precision": ratio(true_approvals, approvals),
        "false_approval_rate": ratio(approvals - true_approvals, total - supports),
        "contradiction_false_approvals": false_approvals(CONTRADICTED),
        "insufficient_false_approvals": false_approvals(INSUFFICIENT),
        "missed_support": ratio(supports - true_approvals, supports),
        "coverage": ratio(approvals, total),
    }
