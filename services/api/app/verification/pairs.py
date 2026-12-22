"""Pair contracts and label mappings.

Direction is fixed: the passage is the premise and the claim is the hypothesis.
Every upstream label vocabulary maps explicitly onto the v1 verdict labels;
anything unknown, missing or ambiguous fails closed.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from app.verification import CONTRADICTED, INSUFFICIENT, LABELS, SUPPORTED, VerificationError

# VitaminC fact verification labels (upstream `get_labels`).
VITAMINC_LABELS: Mapping[str, str] = {
    "SUPPORTS": SUPPORTED,
    "REFUTES": CONTRADICTED,
    "NOT ENOUGH INFO": INSUFFICIENT,
}
# NLI checkpoint class names (`id2label` in the pinned config).
NLI_LABELS: Mapping[str, str] = {
    "entailment": SUPPORTED,
    "contradiction": CONTRADICTED,
    "neutral": INSUFFICIENT,
}


@dataclass(frozen=True)
class Pair:
    """One premise/hypothesis pair with an optional gold label."""

    pair_id: str
    passage: str
    claim: str
    label: str | None = None
    group: str = ""


def normalize(text: str) -> str:
    """Comparison form used only for de-duplication, never for model input."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def map_upstream_label(value: object) -> str:
    if not isinstance(value, str) or value not in VITAMINC_LABELS:
        raise VerificationError(f"unknown upstream label {value!r}")
    return VITAMINC_LABELS[value]


def model_label_order(id2label: Mapping[object, object]) -> tuple[str, ...]:
    """Return verdict labels in the model's logit order, checked by name."""
    ordered: dict[int, str] = {}
    for key, name in id2label.items():
        try:
            index = int(str(key))
        except ValueError:
            raise VerificationError(f"non-integer class index {key!r}") from None
        if not isinstance(name, str) or name.lower() not in NLI_LABELS:
            raise VerificationError(f"unknown model class {name!r}")
        ordered[index] = NLI_LABELS[name.lower()]
    if sorted(ordered) != list(range(len(LABELS))) or set(ordered.values()) != set(LABELS):
        raise VerificationError("model classes are missing, duplicated or misnumbered")
    return tuple(ordered[index] for index in range(len(LABELS)))
