# Contributing to Vigilante

## Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Node 22 with npm (see `apps/web/.nvmrc`)
- Any CPU-only machine; no accelerators are required or used

## Setup

```
make setup
```

Installs locked dependencies for both runtimes. No credentials or environment
variables are required (see `.env.example`).

## Before opening a pull request

```
make check
```

must pass with zero exits for formatting, lint, type checks, both test suites,
the cross-runtime exchange check and the production web build — all offline
after setup.

## Workflow

1. Create a branch: `feature/phase-NN-short-description`, `fix/`, `refactor/`,
   `docs/` or `chore/` with a kebab-case suffix.
2. Make small cohesive commits using Conventional Commits.
3. Open a PR against `main` titled `Phase NN: Description`, `Fix: Description`
   or `Refactor: Description`, and fill in the PR template in order.
4. CI runs `make setup` and `make check` on every pull request; it must pass.

## Code conventions

See `AGENTS.md` for language conventions, branch naming, commit and PR rules,
and notes on the shared validation contract.

## Reporting bugs

Open an issue using the bug report form and include the error code and JSON
Pointer path returned by the validator.
