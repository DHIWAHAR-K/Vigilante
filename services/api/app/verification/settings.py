"""Versioned verification settings and shared file helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.neural_ranking.settings import file_sha256, read_json, write_json

REPO_ROOT = Path(__file__).resolve().parents[4]
BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "verification"
DATA_ROOT = REPO_ROOT / "data" / "verification"
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "verification"
SETTINGS_PATH = BENCHMARK_DIR / "settings.json"


def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    settings: dict[str, Any] = read_json(path)
    return settings


__all__ = [
    "BENCHMARK_DIR",
    "DATA_ROOT",
    "FIXTURE_DIR",
    "REPO_ROOT",
    "SETTINGS_PATH",
    "file_sha256",
    "load_settings",
    "read_json",
    "write_json",
]
