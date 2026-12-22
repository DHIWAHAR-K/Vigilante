"""Versioned settings and canonical hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema

from app.neural_ranking import RankingError
from app.retrieval.corpus import canonical_json

BENCHMARK_DIR = Path(__file__).resolve().parents[4] / "benchmarks" / "ranking"
DEFAULT_SETTINGS = BENCHMARK_DIR / "settings.json"
SETTINGS_SCHEMA = BENCHMARK_DIR / "settings.schema.json"


def digest(value: Any) -> str:
    """SHA-256 of the canonical JSON form of ``value``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RankingError(f"cannot read JSON {path}: {error}") from None
    if not isinstance(document, dict):
        raise RankingError(f"{path} must contain a JSON object")
    return document


def write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_settings(path: Path = DEFAULT_SETTINGS) -> dict[str, Any]:
    document = read_json(path)
    try:
        jsonschema.validate(document, read_json(SETTINGS_SCHEMA))
    except jsonschema.ValidationError as error:
        raise RankingError(f"invalid ranking settings {path}: {error.message}") from None
    return document
