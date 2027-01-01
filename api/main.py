"""Read-only, allowlisted synthetic examples."""

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from api.contract import validate_answer

_FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "tests/fixtures/valid"
FIXTURE_PATHS = {
    name: _FIXTURE_ROOT / f"{name}.json"
    for name in ("supported", "contradicted", "unchecked", "no-evidence")
}
app = FastAPI(title="Vigilante synthetic fixtures")


@app.get("/fixtures/{fixture_id}")
def get_fixture(fixture_id: str) -> dict[str, Any]:
    path = FIXTURE_PATHS.get(fixture_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Fixture not found")
    try:
        return validate_answer(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        # Stored content and filesystem details must not escape the boundary.
        raise HTTPException(status_code=500, detail="Fixture unavailable") from None
