"""In-process tests for the API endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
VALID_BUNDLE = FIXTURES / "valid" / "observatory.json"
INVALID_DIR = FIXTURES / "invalid"

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_validate_returns_unchanged_bundle() -> None:
    text = VALID_BUNDLE.read_text(encoding="utf-8")
    response = client.post(
        "/v1/validate", content=text, headers={"content-type": "application/json"}
    )
    assert response.status_code == 200
    assert response.text == text
    assert response.json() == json.loads(text)


def test_validate_rejects_missing_passage() -> None:
    text = (INVALID_DIR / "missing-passage.json").read_text(encoding="utf-8")
    response = client.post("/v1/validate", content=text)
    assert response.status_code == 422
    assert response.json() == {
        "error": {"code": "E_UNRESOLVED_REF", "path": "/claims/2/passage_ids/0"}
    }


def test_validate_rejects_malformed_json() -> None:
    text = (INVALID_DIR / "malformed-json.json").read_text(encoding="utf-8")
    response = client.post("/v1/validate", content=text)
    assert response.status_code == 422
    assert response.json() == {"error": {"code": "E_PARSE", "path": "/"}}


def test_validate_rejects_wrong_version() -> None:
    text = (INVALID_DIR / "wrong-version.json").read_text(encoding="utf-8")
    response = client.post("/v1/validate", content=text)
    assert response.status_code == 422
    assert response.json() == {"error": {"code": "E_VERSION", "path": "/schema_version"}}


def test_validate_rejects_unknown_field() -> None:
    text = (INVALID_DIR / "unknown-field.json").read_text(encoding="utf-8")
    response = client.post("/v1/validate", content=text)
    assert response.status_code == 422
    assert response.json() == {"error": {"code": "E_SCHEMA", "path": "/"}}


def test_validate_returns_unchanged_200_for_float_offset_tokens() -> None:
    """Integral float offsets stay valid and the raw body is returned unchanged."""
    text = (FIXTURES / "valid" / "observatory-float-offset.json").read_text(encoding="utf-8")
    assert '"start": 27.0,' in text
    response = client.post("/v1/validate", content=text)
    assert response.status_code == 200
    assert response.text == text


def test_validate_returns_structured_422_for_noncanonical_id() -> None:
    """A noncanonical passage ID yields E_PASSAGE_ID, never an internal error."""
    text = (INVALID_DIR / "passage-id-noncanonical.json").read_text(encoding="utf-8")
    response = client.post("/v1/validate", content=text)
    assert response.status_code == 422
    assert response.json() == {"error": {"code": "E_PASSAGE_ID", "path": "/passages/0/id"}}
