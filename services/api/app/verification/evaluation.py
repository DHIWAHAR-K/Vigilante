"""Frozen run manifest, single held-out invocation and the adoption decision."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.verification import VerificationError
from app.verification.calibration import GateCriteria, gate_counts, meets
from app.verification.policy import APPROVED, Scored, decide
from app.verification.settings import file_sha256, read_json, write_json


def build_manifest(files: Mapping[str, Path], values: Mapping[str, Any]) -> dict[str, Any]:
    """Hash every input that must not change before the held-out run."""
    return {
        "files": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in sorted(files.items())
        },
        "values": dict(values),
    }


def verify_manifest(manifest_path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    recorded = read_json(manifest_path)
    if recorded != expected:
        changed = sorted(
            {
                name
                for section in ("files", "values")
                for name in {*recorded.get(section, {}), *expected[section]}
                if recorded.get(section, {}).get(name) != expected[section].get(name)
            }
        )
        raise VerificationError(f"frozen manifest mismatch: {', '.join(changed) or 'structure'}")
    return recorded


def claim_held_out(lock: Path, manifest_path: Path) -> None:
    """Create the lock before scoring; a second invocation is refused."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise VerificationError(
            f"held-out evaluation was already invoked (lock at {lock}); it runs once"
        ) from None
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(file_sha256(manifest_path) + "\n")


def adoption_decision(
    test_rows: Sequence[tuple[Scored, str]],
    mandatory_rows: Sequence[tuple[str, Scored]],
    temperature: float,
    threshold: float | None,
    criteria: GateCriteria,
) -> dict[str, Any]:
    """Live approval mode needs every gate target and no approved wrong date."""
    reasons: list[str] = []
    counts = gate_counts(test_rows, temperature, threshold)
    if threshold is None:
        reasons.append("no_feasible_calibration_threshold")
    else:
        reasons.extend(f"test_{name}" for name in meets(counts, criteria))
    falsely_approved = [
        identifier
        for identifier, scored in mandatory_rows
        if decide(scored, temperature, threshold).decision == APPROVED
    ]
    if falsely_approved:
        reasons.append("mandatory_wrong_date_approved")
    if not mandatory_rows:
        reasons.append("mandatory_wrong_date_cases_missing")
    return {
        "adopted": not reasons,
        "reasons": reasons,
        "test_gate_counts": counts,
        "falsely_approved_mandatory": falsely_approved,
    }


def write_adoption(path: Path, record: dict[str, Any]) -> None:
    write_json(path, record)
