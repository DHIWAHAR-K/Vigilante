# Vigilante

Vigilante checks generated claims against cited evidence. Phase 01 delivers only the
engineering foundation: a shared validation contract, semantic validators in two
runtimes, a minimal API and a static web fixture page. There is **no retrieval, no
model download, no training, no live search, no chat, no accounts and no deployment**
in this phase.

## Actual capabilities

- One strict JSON Schema draft 2020-12 bundle (`contracts/v1/bundle.schema.json`)
  shared by both runtimes, describing questions, passages, claims and verdicts with
  snake_case keys and `schema_version: "1"`.
- Semantic validation beyond the schema, implemented independently in Python
  (`services/api`) and TypeScript (`apps/web`): stable passage IDs
  (`snapshot_id:source_id:start:end` with colon-free components), identical source
  metadata per snapshot/source pair, zero-based half-open Unicode code point offsets
  with exact slice equality, reference resolution, exactly one verdict per cited
  pair, and answered/abstained status rules. Offset tokens may use any integral
  JSON number form (`27`, `27.0`, `2.7e1`); passage IDs always use the canonical
  integer spelling, and source identity is the `(snapshot_id, source_id)` pair.
- Stable error codes and JSON Pointer paths, without echoing payloads:
  `E_PARSE`, `E_VERSION`, `E_SCHEMA`, `E_NONFINITE`, `E_DUPLICATE_ID`,
  `E_PASSAGE_ID`, `E_SOURCE_MISMATCH`, `E_OFFSETS`, `E_SLICE`, `E_UNRESOLVED_REF`,
  `E_EXTRA_VERDICT`, `E_DUPLICATE_VERDICT`, `E_MISSING_VERDICT`, `E_STATUS`.
- `GET /health` and `POST /v1/validate` (200 with the unchanged bundle, or 422 with
  error code and path).
- A static fixture page (`/fixture`) rendering a claim, cited excerpt, annotation
  and abstention from shared fixture data, labeled "Fixture data, not model output".
  It renders at build time and never calls the API.
- A cross-runtime exchange check proving both runtimes accept the same bundles and
  reject every mutation with matching error categories.

## Structure

```
contracts/v1/bundle.schema.json   Shared JSON Schema draft 2020-12 bundle
services/api                      Python 3.12 API (FastAPI, uv, pytest, Ruff, mypy)
apps/web                          Node 22 web app (Next.js, React, Ajv, ESLint, Prettier)
tests/fixtures/valid              Shared valid fixture (example.invalid sources)
tests/fixtures/invalid           One independent mutation per constraint + manifest
scripts/exchange.py               Cross-runtime exchange check
Makefile                          make setup / make check
```

## Setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/), Node 22 with npm, a
CPU-only machine (developed and verified on an Apple M3 Max MacBook Pro). `uv` will
use its own managed Python 3.12 if the system does not provide one.

```
make setup
```

Installs locked dependencies for both runtimes (`uv sync --locked`,
`npm ci`). No configuration, credentials or environment variables are needed; see
`.env.example`. Next.js telemetry is disabled and no remote fonts are used.

## Checks

```
make check
```

Runs every offline gate after setup; all must exit zero:

- Python: `ruff format --check`, `ruff check`, `mypy` (strict), `pytest`
- Web: Prettier check, ESLint, `tsc --noEmit`, Node test runner, `next build`
  (static export to `apps/web/out`)
- Cross-runtime exchange: both runtimes validate every fixture and agree on
  every rejection category

## Running the API

```
cd services/api
uv run uvicorn app.main:app --port 8000
```

Smoke paths:

```
curl http://127.0.0.1:8000/health
# {"status":"ok"}

curl -X POST http://127.0.0.1:8000/v1/validate \
  -H 'content-type: application/json' \
  --data @tests/fixtures/valid/observatory.json
# 200 with the unchanged bundle

curl -X POST http://127.0.0.1:8000/v1/validate \
  -H 'content-type: application/json' \
  --data @tests/fixtures/invalid/missing-passage.json
# 422 {"error":{"code":"E_UNRESOLVED_REF","path":"/claims/2/passage_ids/0"}}
```

Run `python -m app.cli <bundle.json>` for the same validation without the HTTP layer.

## Running the web app

```
cd apps/web
npm run dev        # development server
npm run build      # static export to out/
```

Open `/fixture` for the fixture page (after a build, `out/fixture.html` is a
standalone static page that needs no server and no API).

## Limitations

- Phase 01 validates annotated examples only; verdicts are fixture data, not model
  output, and nothing here performs retrieval or inference.
- `source_text` embeds the original source inside each passage for offline
  checking; this is a fixture convenience, not a production storage decision.
- The web fixture page is a static export with no interactivity or API wiring.
- No authentication, rate limiting, deployment or observability yet.
