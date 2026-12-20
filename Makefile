SHELL := /bin/bash

# Next.js telemetry stays disabled for every target in this file.
export NEXT_TELEMETRY_DISABLED := 1

.PHONY: setup check python-checks web-checks exchange

## setup: install locked dependencies for both runtimes (requires network once)
setup:
	cd services/api && uv sync --locked
	cd apps/web && npm ci

## check: run every offline quality gate; all must exit zero
check: python-checks web-checks exchange
	@echo "All checks passed."

## python-checks: formatting, lint, types and tests for services/api
python-checks:
	cd services/api && uv run --no-sync ruff format --check .
	cd services/api && uv run --no-sync ruff check .
	cd services/api && uv run --no-sync mypy app
	cd services/api && uv run --no-sync pytest

## web-checks: formatting, lint, types, tests and production build for apps/web
web-checks:
	cd apps/web && npm run format:check
	cd apps/web && npm run lint
	cd apps/web && npm run typecheck
	cd apps/web && npm test
	cd apps/web && npm run build

## exchange: cross-runtime fixture round-trip and rejection-category comparison
exchange:
	cd services/api && uv run --no-sync python ../../scripts/exchange.py
