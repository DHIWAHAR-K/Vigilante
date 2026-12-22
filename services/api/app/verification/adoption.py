"""Consistency between the adoption record and the frozen held-out run.

Serving needs only the artifacts the run left beside the record: the frozen
manifest, the calibration record, the held-out lock and the held-out report.
Original training data is not required. These checks detect stale, missing or
mixed artifacts; they are not protection against a deliberate local forger.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.verification import POLICY_VERSION, VerificationError
from app.verification.calibration import GateCriteria, meets
from app.verification.settings import BENCHMARK_DIR, file_sha256, load_settings, read_json

MANIFEST_NAME = "run-manifest.json"
CALIBRATION_NAME = "calibration.json"
LOCK_NAME = "heldout.lock"
REPORT_NAME = "reports/evaluation-held-out.json"
CHOICES = ("stock", "finetuned")
OUTCOME_KEYS = (
    "adopted",
    "reasons",
    "test_gate_counts",
    "falsely_approved_mandatory",
    "mandatory_ids",
)


@dataclass(frozen=True)
class AdoptedPolicy:
    checkpoint: Path
    model_version: str
    temperature: float
    threshold: float
    max_length: int


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def mandatory_ids(path: Path = BENCHMARK_DIR / "challenge.json") -> list[str]:
    return sorted(c["id"] for c in read_json(path)["cases"] if c.get("mandatory_wrong_date"))


def valid_threshold(value: Any) -> bool:
    return isinstance(value, float) and 0.5 <= value <= 0.99


def valid_temperature(value: Any) -> bool:
    return isinstance(value, float) and math.isfinite(value) and value > 0


def choose(models: Mapping[str, Any]) -> str:
    """Selection macro-F1 only; ties keep the stock checkpoint."""
    tuned, stock = (models[name]["selection_macro_f1"] for name in ("finetuned", "stock"))
    return "finetuned" if tuned > stock else "stock"


def _same(*values: Any) -> bool:
    return all(type(v) is type(values[0]) and v == values[0] for v in values)


def validate_adoption(path: Path) -> AdoptedPolicy:
    """Reconcile the record with everything the frozen run wrote; raise on any gap."""
    record = read_json(path)
    require(
        record.get("adopted") is True and record.get("policy_version") == POLICY_VERSION,
        "the checkpoint is not adopted under the current policy",
    )
    root = path.parent
    manifest_path, calibration_path = root / MANIFEST_NAME, root / CALIBRATION_NAME
    report_path, lock_path = root / REPORT_NAME, root / LOCK_NAME
    for needed in (manifest_path, calibration_path, report_path, lock_path):
        require(needed.is_file(), f"adoption artifact is missing: {needed.name}")

    digest = file_sha256(manifest_path)
    require(
        record.get("manifest_sha256") == digest,
        "the adoption record names a different frozen manifest",
    )
    require(
        lock_path.read_text(encoding="utf-8").strip() == digest,
        "the held-out run used a different frozen manifest",
    )
    manifest = read_json(manifest_path)
    values, calibration = manifest["values"], read_json(calibration_path)
    require(
        manifest["files"]["calibration"]["sha256"] == file_sha256(calibration_path),
        "the calibration record changed after freeze",
    )
    require(
        _same(POLICY_VERSION, values["policy_version"], calibration["policy_version"]),
        "policy versions disagree",
    )
    chosen = record.get("chosen")
    require(
        chosen in CHOICES
        and _same(chosen, values["chosen"], calibration["chosen"], choose(calibration["models"])),
        "the chosen checkpoint is inconsistent",
    )
    entry = calibration["models"][chosen]
    require(
        _same(
            record.get("model_version"),
            entry["model_version"],
            values["chosen_model_version"],
            values["inputs"]["models"][chosen],
        ),
        "model revisions disagree",
    )
    temperature, threshold = record.get("temperature"), record.get("threshold")
    require(
        valid_temperature(temperature)
        and _same(temperature, entry["temperature"], values["temperatures"][chosen]),
        "the temperature differs from the calibrated and frozen value",
    )
    require(
        valid_threshold(threshold)
        and _same(threshold, entry["threshold"], values["thresholds"][chosen]),
        "the support threshold differs from the calibrated and frozen value",
    )
    settings = load_settings()
    max_length = record.get("max_length")
    require(
        _same(max_length, values["max_length"], settings["training"]["max_length"]),
        "the maximum length differs from the evaluated value",
    )

    require(
        record.get("report_sha256") == file_sha256(report_path),
        "the held-out report differs from the adopted one",
    )
    outcome = read_json(report_path)["gate_outcome"]
    require(
        all(record.get(key) == outcome[key] for key in OUTCOME_KEYS),
        "the adoption record disagrees with the held-out gate outcome",
    )
    expected = mandatory_ids()
    require(
        outcome["adopted"] is True
        and outcome["reasons"] == []
        and outcome["falsely_approved_mandatory"] == []
        and bool(expected)
        and outcome["mandatory_ids"] == expected == values["mandatory_ids"],
        "the mandatory wrong-date gate did not pass",
    )
    require(
        values["gate"] == settings["gate"]
        and not meets(outcome["test_gate_counts"], GateCriteria(**settings["gate"])),
        "the held-out gate targets are not met",
    )
    return AdoptedPolicy(
        Path(record["checkpoint"]),
        record["model_version"],
        record["temperature"],
        record["threshold"],
        record["max_length"],
    )
