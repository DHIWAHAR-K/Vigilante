# Contributing

## Local setup

Read `README.md` and `AGENTS.md`. Use Python 3.12, uv (tested with 0.5.24), Node 24, npm and Make from the repository root. CPU-only setup works on Apple Silicon/M3 Max and Linux; no model, GPU or credentials are required.

```sh
make setup
make test
make check
make build
```

Setup uses `uv sync --frozen` and `npm ci` with committed `uv.lock` and `web/package-lock.json`. Keep dependency updates intentional and reproducible; never install globally. Setup needs registry access. Tests, checks and builds use local installed dependencies and local assets. Preserve socket blocking in Python tests and mock HTTP in web tests. On supported macOS systems, rerun `sandbox-exec -p '(version 1)(allow default)(deny network*)' make test` after setup for an OS-enforced no-network run.

`make test-contracts` runs both contract suites and real JSON handoffs through Python, TypeScript and Python. `make test-api` tests the read-only fixture endpoint; `make test-web` tests rendering, keyboard interaction, selection, stale-state clearing and sanitized failures. `make check` runs Ruff format/lint, mypy, ESLint, tsc and Prettier. `make build` produces the Next.js production build without fetching fonts or sending telemetry. Never weaken assertions or remove test cases to get a pass.

Run `make api` and `make web` in separate terminals, then inspect http://127.0.0.1:3000/. The API binds port 8000; the web app binds port 3000. Stop only your own processes with Ctrl-C. Do not terminate unrelated listeners. Use `npm --prefix web run dev -- --port 3001` if the default web port is occupied. Verify all four fixtures, exact evidence text, keyboard selection, empty/unchecked states, outage recovery and malformed data in the actual UI in addition to automated tests. Report browser evidence separately from component tests.

## Change process

Only the initial bootstrap was authorized directly on `main`. Subsequent changes require approved scope and a reviewed branch, using `feature/phase-NN-slug` or `fix/phase-NN-slug` with the approved phase number. Do not begin another phase, retrieval, training, generation or deployment without authorization.

Keep contract logic independent of HTTP/UI in `api/contract.py` and `web/src/lib/contract.ts`. Update the shared schema and shared synthetic fixtures together when the approved contract changes. Preserve code-point offsets, source strings, snapshot identities and citation array order. Preassigned labels must never be presented as actual verification results. Naming is snake_case on the wire/Python and camelCase for TypeScript locals.

Use Conventional Commits, for example `fix: preserve exact citation offsets`. Before committing:

```sh
git status --short
git diff --check
git diff --cached --check
git diff --cached --name-status
git diff --cached
```

Inspect complete staged contents, dependency/lockfile changes and the complete outgoing diff, not just filenames. Run the relevant tests and quality gates and record exact outcomes, failures and skipped checks. CI retains the repository-hygiene job and adds the same documented setup, test, check and build commands. Report hosted CI status separately; configured checks are not evidence of a successful hosted run.

## Privacy and review

Keep secrets, private planning, datasets, indexes, model checkpoints and training outputs out of Git. The root `.clearcraft/` workspace is private and ignored. Do not force-add ignored files, bypass safeguards, replace existing hooks or copy private contents into public files, issues, logs or reviews.

Verify effective exclusions with:

```sh
git check-ignore --no-index -v .clearcraft/privacy-check .env .venv/privacy-check datasets/privacy-check indexes/privacy-check checkpoints/privacy-check training_outputs/privacy-check
```

Ensure none of these paths is tracked. Update affected README, API/configuration examples and contributor guidance in the same PR, or explain why existing documentation remains accurate. Follow `.github/pull_request_template.md` in order using public-safe details only. Resolve review findings and stop for owner review before merge. Do not push, create a hosted PR, merge, deploy or change repository settings without authorization. Withholding an unmerged branch and stopping local processes is the pre-merge rollback; any later revert requires owner review and repeated quality/privacy checks.
