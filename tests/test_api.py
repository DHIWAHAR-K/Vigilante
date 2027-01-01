import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.contract import validate_answer
from api.main import FIXTURE_PATHS, app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.mark.parametrize(
    "fixture_id", ["supported", "contradicted", "unchecked", "no-evidence"]
)
def test_fixture(client: TestClient, fixture_id: str) -> None:
    response = client.get(f"/fixtures/{fixture_id}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    value = response.json()
    assert validate_answer(value) == json.loads(
        FIXTURE_PATHS[fixture_id].read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("fixture_id", ["unknown", "supported.json", "..", "%2e%2e"])
def test_unknown(client: TestClient, fixture_id: str) -> None:
    response = client.get(f"/fixtures/{fixture_id}")
    assert response.status_code == 404


@pytest.mark.parametrize(
    "contents",
    ["not json: PRIVATE_SENTINEL", '{"private":"PRIVATE_SENTINEL"}', "\ud800"],
)
def test_safe_invalid_storage(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contents: str,
) -> None:
    path = tmp_path / "PRIVATE_SENTINEL.json"
    path.write_bytes(contents.encode("utf-8", errors="surrogatepass"))
    monkeypatch.setitem(FIXTURE_PATHS, "supported", path)
    response = client.get("/fixtures/supported")
    assert response.status_code == 500
    assert response.json() == {"detail": "Fixture unavailable"}
    assert "PRIVATE_SENTINEL" not in response.text
    assert str(tmp_path) not in response.text


def test_missing_storage(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(FIXTURE_PATHS, "supported", tmp_path / "absent.json")
    response = client.get("/fixtures/supported")
    assert response.status_code == 500
    assert response.json() == {"detail": "Fixture unavailable"}


def test_unknown_never_reads_storage(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_read(*args: object, **kwargs: object) -> str:
        pytest.fail("Unknown IDs must not read the filesystem")

    monkeypatch.setattr(Path, "read_text", forbidden_read)
    assert client.get("/fixtures/not-allowlisted").status_code == 404


def test_no_write_route(client: TestClient) -> None:
    assert client.post("/fixtures/supported", json={}).status_code == 405
    assert client.post("/ask", json={}).status_code == 404
