# vigilante-api

FastAPI service for the Vigilante Phase 01 offline proof.

- `GET /health` — liveness plus contract schema version.
- `GET /api/dev/fixtures` — development only (`VIGILANTE_ENV=development`). Returns the validated
  synthetic fixture bundle from `tests/fixtures/`; returns 404 in any other mode.

Run from the repository root with `make dev`, or directly:

```bash
uv sync
VIGILANTE_ENV=development uv run uvicorn app.main:app --reload --port 8000
```
