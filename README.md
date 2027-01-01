# Vigilante

Vigilante is a planned citation-verifying AI answer engine. The intended stack is Python, FastAPI and Next.js, with hybrid retrieval, a trained reranker and a trained claim verifier.

**Delivered: a local synthetic-fixture contract inspector.** A read-only FastAPI endpoint, shared JSON Schema, independent Python/TypeScript validators and a Next.js inspector demonstrate citation identity and exact evidence offsets. Labels and confidence values are preassigned examples, **not live verification or model outputs**.

There is no ingestion, search, generation, chat, `POST /ask`, training, real corpus, authentication, storage service or deployment.

## Getting started

Use Git, Make, **Python 3.12**, **Node 24**, npm and uv (tested with uv 0.5.24). Python is constrained to 3.12 by `pyproject.toml` and `.python-version`; Node is constrained to 24 by `web/package.json`. Provision those tools before setup; no global package installation is required by the project. Clone `https://github.com/DHIWAHAR-K/Vigilante.git` and work from its root:

```sh
make setup
make test
make check
make build
```

`make setup` creates the local `.venv` with `uv sync --frozen` and installs web dependencies with `npm ci`. Commit both `uv.lock` and `web/package-lock.json` when intentionally updating dependencies. Subsequent test/check/start commands use the installed environment without implicit Python dependency synchronization. Setup requires package-registry access; tests require no external network, credentials, GPU, model or running service. Build uses no external fonts or assets and disables Next.js telemetry.

CPU-only setup is identical on Apple Silicon, including M3 Max, and Linux. No Metal/CUDA configuration or training assets are needed. Python 3.12 and Node 24 must be on the local toolchain; uv may locate an existing 3.12 interpreter. Do not install application dependencies globally.

## Run locally

Use two terminals from the repository root:

```sh
make api
```

```sh
make web
```

The API binds `127.0.0.1:8000`; the inspector is at http://127.0.0.1:3000/. These commands run in the foreground. If either port is occupied, stop your own process or choose a different web port with `npm --prefix web run dev -- --port 3001`; do not terminate unrelated processes. Stop each process with Ctrl-C. There is no database or persistent service to tear down.

```sh
curl -fsS http://127.0.0.1:8000/fixtures/supported
```

The response is a complete validated envelope with `schema_version: "1.0"`, question, sources, passages, claims and verdicts. Example fields from the supported response (abridged, not a standalone envelope):

```json
{
  "schema_version": "1.0",
  "outcome": "answered",
  "evidence": { "start": 49, "end": 68 }
}
```

The allowlisted fixture IDs are `supported`, `contradicted`, `unchecked` and `no-evidence`. Unknown IDs return 404 with `{"detail":"Fixture not found"}`. Invalid or unreadable stored fixtures return a generic 500 with `{"detail":"Fixture unavailable"}` and no source text, paths or traceback. No request input is converted into a filesystem path; no write endpoint is provided.

The browser requests only same-origin `/api/fixtures/{id}`. The Next.js server requests only the fixed local API, rejects redirects and validates responses before forwarding them. Upstream failures or malformed data produce generic 503 responses. The inspector also validates in-browser and replaces prior results with an unavailable state; selection immediately clears old labels and evidence. Restart the API and select another fixture to recover after an outage.

## Inspect evidence

Select a fixture with the labeled native selector, then select a citation button with mouse or keyboard. All text is rendered as plain text. Supported and contradicted labels have marked evidence; unchecked has no confidence, model version or evidence span. No-evidence is a separate envelope outcome with empty claims and verdicts.

Offsets are **zero-based Unicode code points**, start-inclusive and end-exclusive, into the exact source text. Neither runtime trims nor normalizes text. The example begins with an emoji; the first selected citation is `passage-2` even though both passages share one source. Its literal evidence is `The gate is closed.` at `[49, 68)`, ending at the source boundary. Selecting `passage-1` changes the evidence to `The dome is blue.`. JavaScript uses code-point iteration, not native UTF-16 slicing.

The contract uses closed objects, required fields, no coercion/default filling, unique identities, exact citation/verdict pairs and contained ranges. Source identity and snapshot identity are separate; only one snapshot per source is allowed in an envelope. Checked fixture results identify `fixture-v1`; retrieval scores never imply verdicts. The shared schema defines explicit Unicode whitespace for nonblank fields. Offsets are mathematical integers, so JSON `31.0` and `31` have the same meaning. Offsets are bounded by the JavaScript safe-integer limit. Retrieval scores may be any finite binary64 number (up to ±1.7976931348623157e308); confidence is finite in `[0,1]`. Fractional scores are allowed. JavaScript uses binary64 numbers, so integer scores beyond its safe-integer range may lose precision; scores do not encode citation identity or verdicts.

## Development and verification

| Command | Checks |
| --- | --- |
| `make setup` | Frozen uv and npm lockfile installs |
| `make test` | All three focused targets below, including the real cross-runtime handoff |
| `make test-contracts` | Python and TypeScript shared valid/invalid cases, then Python → TypeScript → Python JSON handoffs |
| `make test-api` | Four valid responses, unknown IDs, sanitized stored-data failures |
| `make test-web` | Component/route tests: labels, exact spans, keyboard controls, stale-state clearing and errors |
| `make check` | Ruff formatting/lint, strict mypy, ESLint, strict TypeScript, Prettier |
| `make build` | Production Next.js build |

The handoff uses the locally installed Node/tsx helper and fails if either runtime or the fixture matrix is missing. It checks equal parsed values and preserved array order; whitespace in JSON serialization is not significant. Tests use synthetic local files and mocked HTTP, and Python tests block socket access. On macOS, after installation, an additional OS-level no-network run is:

```sh
sandbox-exec -p '(version 1)(allow default)(deny network*)' make test
```

This command depends on macOS sandbox support; it is not a portable Linux command. Separately smoke-test the running inspector and API, including all four selections and selection after stopping the API. Use a controlled same-origin response stub to test malformed data. Automated component tests do not replace real-browser interaction checks.

Repository layout:

- `api/`: independent contract validator and read-only fixture service.
- `contracts/v1/answer.schema.json`: shared Draft 2020-12 wire schema.
- `tests/fixtures/`: shared synthetic valid and malformed envelopes; Python tests live in `tests/`.
- `web/`: Next.js inspector, TypeScript validator, component/route tests and lockfile.
- `scripts/check_roundtrip.py`: actual cross-runtime contract handoff.
- `Makefile`, `pyproject.toml`, `uv.lock`: reproducible development commands and Python tooling.
- `.github/workflows/ci.yml`: existing repository-hygiene checks plus install, test, static-check and build jobs.

CI has read-only repository permissions. Report hosted results separately from local runs. Follow `AGENTS.md`, `CONTRIBUTING.md` and the repository PR template; review complete staged contents and run `git diff --check` before committing.

## Privacy and limitations

Do not commit secrets, private planning, local environments, datasets, generated indexes, model checkpoints or training outputs. The root `.clearcraft/` workspace remains ignored. Ignore rules and local hooks are safeguards, not secret scanners or guarantees against copied confidential content.

This desktop-first local demonstration is not production software, a deployed service, a trained verifier or an evaluation result. No real evidence correctness is inferred from synthetic labels. Rollback before merge means withholding changes and stopping local processes; after merge, propose an owner-reviewed revert and repeat the checks. There is no data migration. Any broader functionality, deployment, publication or spending requires separate approval.
