# Vigilante

An answer engine that connects claims to exact passages and checks whether the evidence supports them. Phase 01 proves a citation can travel from a local fixture to the browser and open the correct passage — no model, network search, API key or GPU required.

Start with the [build checklist](ROADMAP.md) and [contribution guide](CONTRIBUTING.md).

## Layout

- `api/` — FastAPI service (Python 3.13, uv, Ruff, mypy, pytest).
- `web/` — React + Vite fixture viewer (TypeScript, ESLint, Vitest).
- `contracts/schema/v1.json` — single schema source; Python and TypeScript types are generated from it.
- `tests/fixtures/v1/` — synthetic offline bundles (supported, contradicted and missing-evidence claims).

## Setup

Prerequisites: [uv](https://docs.astral.sh/uv/) and Node (see `.nvmrc`; Python version is pinned in `.python-version`). Works on macOS arm64 and CPU-only Linux; every test runs offline.

```bash
cp .env.example .env   # optional; no credentials needed
make setup             # uv sync --locked && npm ci
make check             # lint + typecheck + tests + schema drift check
make dev               # API on :8000 and web on :5173, Ctrl-C stops both
```

`make codegen` regenerates `api/app/contracts/v1.py` and `web/src/contracts/v1.ts` after any schema edit. `make check` fails if the committed types drift from the schema.

## Development flow

1. `make dev` starts the API in development mode and the Vite dev server with a proxy, so the browser never deals with CORS.
2. Open http://localhost:5173 to see the connection state and the fixture bundle. Click a citation number to highlight the exact code-point span; the claim with no evidence shows no citation.
3. Stop both processes with Ctrl-C.

Optional: install the pre-commit hooks once with `uv tool install pre-commit && pre-commit install`. They run the same Ruff and ESLint checks as CI.

## Troubleshooting

- **Port already in use:** override with `make dev API_PORT=8001 WEB_PORT=5174`, or free the port (`lsof -i :8000`).
- **Web shows "API unavailable":** the API is not running or `VIGILANTE_ENV` is not `development`; the fixture route is hidden by design in any other mode.
- **Schema drift failure in `make check`:** run `make codegen` and commit the regenerated files.
- **uv cannot find the pinned Python:** run `uv python install` once, or let `make setup` fetch it automatically.
