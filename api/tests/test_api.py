"""API tests: health, development-only fixture view, and fixture round-trip."""

from fastapi.testclient import TestClient

from app.main import create_app
from app.validation import load_fixture_bundle


def test_health_reports_ok_and_schema_version() -> None:
    client = TestClient(create_app(env="development"))
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["schema_version"] == "v1"
    assert body["environment"] == "development"


def test_dev_fixture_view_serves_validated_bundle() -> None:
    client = TestClient(create_app(env="development"))
    response = client.get("/api/dev/fixtures")
    assert response.status_code == 200
    assert response.json() == load_fixture_bundle().model_dump(mode="json")


def test_fixture_view_hidden_outside_development() -> None:
    for env in ("production", "", "test"):
        client = TestClient(create_app(env=env))
        assert client.get("/api/dev/fixtures").status_code == 404
        assert client.get("/health").status_code == 200
