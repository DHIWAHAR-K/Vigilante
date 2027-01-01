# Repository guidance

## Scope and architecture

Vigilante currently implements a local synthetic-fixture citation inspector, not the planned full answer engine. Python/FastAPI serves four validated examples; Next.js/TypeScript displays preassigned labels and exact evidence spans. Hybrid retrieval, trained reranking, claim-verifier training, ingestion, generation, chat and deployment do not exist. Do not add these or external services without separately approved scope.

Keep contract logic in `api/contract.py` and `web/src/lib/contract.ts`, independent of HTTP and UI. Use the shared closed Draft 2020-12 schema in `contracts/v1/answer.schema.json` and shared synthetic fixtures under `tests/fixtures/`. Validate structure and relationships without coercion/default filling. Preserve array order and exact source strings. Offsets are half-open Unicode code points, not UTF-16 units. Use snake_case in Python and on the wire, camelCase for TypeScript locals, and strict typing. Do not infer verdicts from retrieval scores.

Keep public documentation accurate about delivered behavior. Private planning belongs only in the ignored root `.clearcraft/` workspace; never copy its contents into public files, commit messages, logs or review descriptions. Treat secrets and restricted data as sensitive, and indexes, datasets, checkpoints and training outputs as non-source artifacts.

## Development

Use Python 3.12, uv, Node 24, npm and Make. `make setup` installs into `.venv` and `web/node_modules` from `uv.lock` and `web/package-lock.json`; keep dependencies reproducible and never install globally. `make api` and `make web` start foreground loopback services on ports 8000 and 3000. Disable framework telemetry, use local assets, and stop owned processes after verification. Never terminate unrelated listeners.

Run `make test` (Python/TypeScript contract tests and real cross-runtime JSON handoff, API tests and web tests), `make check` (Ruff, mypy, ESLint, tsc, Prettier) and `make build`. Focused targets are `make test-contracts`, `make test-api` and `make test-web`. Tests require no external requests, credentials, GPU or model; preserve Python socket blocking and mock web requests. Re-run with external access disabled after installation when supported. Exercise the actual UI separately for evidence, keyboard interaction, stale-state clearing and failure recovery. Never weaken checks or assertions to obtain a pass.

CI in `.github/workflows/ci.yml` retains repository hygiene and adds locked setup, tests, static checks and production build. Distinguish local evidence from hosted results. Run `git diff --check` and review the full staged diff. Update affected README, contributor guidance, API/configuration examples and tests in the same change.

## Delivery

Work only on the approved branch and scope. Initial bootstrap alone was authorized directly on `main`; subsequent changes require an approved branch and review. Inspect staged names and complete contents, exclude private material, use Conventional Commits and update affected documentation in the same PR. Follow the repository PR template and stop for review before merge. Never overwrite existing hooks, bypass safeguards, push, deploy, merge or begin another phase without authorization.
