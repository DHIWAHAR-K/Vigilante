"""Tests for the semantic bundle validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.validate import parse, validate_document

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
VALID_BUNDLE = FIXTURES / "valid" / "observatory.json"
INVALID_DIR = FIXTURES / "invalid"


def load(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_valid_fixture_passes() -> None:
    result = validate_document(load(VALID_BUNDLE))
    assert result["valid"] is True
    assert isinstance(result["bundle"], dict)


def test_valid_fixture_round_trips_through_the_parser() -> None:
    text = load(VALID_BUNDLE)
    parsed = parse(text)
    assert json.loads(json.dumps(parsed)) == json.loads(text)


@pytest.mark.parametrize(
    "name",
    sorted(json.loads((INVALID_DIR / "manifest.json").read_text(encoding="utf-8"))),
)
def test_invalid_fixture_rejected_with_expected_code(name: str) -> None:
    expected = json.loads((INVALID_DIR / "manifest.json").read_text(encoding="utf-8"))[name]
    result = validate_document(load(INVALID_DIR / name))
    assert result["valid"] is False
    assert result["code"] == expected, name
    assert result["path"].startswith("/")


def test_missing_passage_reports_unresolved_reference() -> None:
    result = validate_document(load(INVALID_DIR / "missing-passage.json"))
    assert result == {
        "valid": False,
        "code": "E_UNRESOLVED_REF",
        "path": "/claims/2/passage_ids/0",
    }


def test_non_bmp_offsets_are_code_points() -> None:
    """The tour passage sits after an emoji, so code-unit offsets would slip."""
    bundle: dict[str, Any] = json.loads(load(VALID_BUNDLE))
    passage = bundle["passages"][2]
    source_text: str = passage["source_text"]
    start: int = passage["start"]
    end: int = passage["end"]
    assert source_text[0] == "\U0001f320"
    assert len(source_text[0]) == 1  # one code point, two UTF-16 code units
    assert source_text[start:end] == passage["text"]
    assert source_text.find(passage["text"]) == start
    naive_code_unit_offset = (
        source_text.encode("utf-16-le").find(passage["text"].encode("utf-16-le")) // 2
    )
    assert naive_code_unit_offset == start + 1  # UTF-16 slicing would miss the span


def test_error_object_carries_code_and_path() -> None:
    result = validate_document(load(INVALID_DIR / "wrong-version.json"))
    assert result == {"valid": False, "code": "E_VERSION", "path": "/schema_version"}
