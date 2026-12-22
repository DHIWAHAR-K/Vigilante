"""Owner-approved, immutable model and dataset artifacts.

Every artifact is pinned in ``benchmarks/ranking/artifacts.json``. Nothing may
be fetched or loaded until its entry is marked ``approved`` by the owner, and
every file is re-hashed before use.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.settings import BENCHMARK_DIR, file_sha256, read_json

ARTIFACTS_PATH = BENCHMARK_DIR / "artifacts.json"
MODEL_ROOT = Path(__file__).resolve().parents[4] / "data" / "ranking"


def approved_entry(name: str, path: Path = ARTIFACTS_PATH) -> dict[str, Any]:
    entry = read_json(path).get("artifacts", {}).get(name)
    if not isinstance(entry, dict):
        raise RankingError(f"unknown artifact {name!r} in {path}")
    if entry.get("approved") is not True:
        raise RankingError(
            f"BLOCKED: artifact {name!r} is not approved by the owner; "
            "see docs/neural-ranking.md for the approval record"
        )
    return entry


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def verify_file(path: Path, record: dict[str, Any]) -> None:
    if not path.is_file():
        raise RankingError(f"missing artifact file {path}")
    if path.stat().st_size != record["size"]:
        raise RankingError(f"size drift for artifact file {path.name}")
    if "sha256" in record:
        matches = file_sha256(path) == record["sha256"]
    else:
        matches = git_blob_sha1(path.read_bytes()) == record["git_sha1"]
    if not matches:
        raise RankingError(f"digest drift for artifact file {path.name}")


def model_dir(name: str, root: Path = MODEL_ROOT) -> Path:
    """Return the verified local directory of an approved model artifact."""
    entry = approved_entry(name)
    directory = root / name
    for record in entry["files"]:
        verify_file(directory / record["name"], record)
    return directory
