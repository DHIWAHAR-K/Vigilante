"""Owner-approved model and dataset files for verification.

Nothing is fetched or loaded unless its ledger entry is marked ``approved``.
Ranking approvals never carry over.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.neural_ranking.artifacts import verify_file
from app.verification import VerificationError
from app.verification.settings import BENCHMARK_DIR, DATA_ROOT, read_json

ARTIFACTS_PATH = BENCHMARK_DIR / "artifacts.json"
ARTIFACT_ROOT = DATA_ROOT / "artifacts"


def approved_entry(name: str, path: Path = ARTIFACTS_PATH) -> dict[str, Any]:
    entry = read_json(path).get("artifacts", {}).get(name)
    if not isinstance(entry, dict):
        raise VerificationError(f"unknown artifact {name!r} in {path}")
    if entry.get("approved") is not True:
        raise VerificationError(f"BLOCKED: artifact {name!r} is not approved by the owner")
    return entry


def artifact_dir(name: str, root: Path = ARTIFACT_ROOT, ledger: Path = ARTIFACTS_PATH) -> Path:
    """Return the verified local directory of an approved artifact."""
    directory = root / name
    for record in approved_entry(name, ledger)["files"]:
        verify_file(directory / record["name"], record)
    return directory
