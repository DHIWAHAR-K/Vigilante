SHELL := /bin/bash

# Next.js telemetry stays disabled for every target in this file.
export NEXT_TELEMETRY_DISABLED := 1

.PHONY: setup check python-checks web-checks exchange retrieval-demo retrieval-eval retrieval-eval-real viewer-index viewer-api viewer-web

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

## retrieval-demo: offline synthetic retrieval example (build, ask, abstain)
retrieval-demo:
	cd services/api && uv run --no-sync python -m app.retrieval.cli demo \
		--corpus ../../tests/fixtures/retrieval/corpus

## retrieval-eval: frozen evaluation with explicit local paths (synthetic by default)
## Override with make retrieval-eval CORPUS=... QUESTIONS=... JUDGMENTS=... REPORT=...
CORPUS ?= ../../tests/fixtures/retrieval/corpus
QUESTIONS ?= ../../tests/fixtures/retrieval/questions.json
JUDGMENTS ?= ../../tests/fixtures/retrieval/judgments.json
REPORT ?= ../../.retrieval/eval-report.json
INDEX_OUT ?= ../../.retrieval/eval-index.json
CORPUS_KIND ?= synthetic
SPLITS ?= development,held_out
retrieval-eval:
	cd services/api && uv run --no-sync python -m app.retrieval.cli evaluate \
		--corpus $(CORPUS) \
		--questions $(QUESTIONS) \
		--judgments $(JUDGMENTS) \
		--report $(REPORT) \
		--index-out $(INDEX_OUT) \
		--corpus-kind $(CORPUS_KIND) \
		--splits $(SPLITS)

## retrieval-eval-real: evaluation on the locally acquired Wikipedia snapshot
## (run scripts/acquire_wikipedia.py first; article content stays outside Git)
retrieval-eval-real:
	$(MAKE) retrieval-eval \
		CORPUS=../../data/retrieval-wikipedia \
		QUESTIONS=../../benchmarks/wikipedia/questions.json \
		JUDGMENTS=../../benchmarks/wikipedia/judgments.json \
		REPORT=../../.retrieval/real-eval-report.json \
		INDEX_OUT=../../.retrieval/real-eval-index.json \
		CORPUS_KIND=wikipedia

## viewer-index: build and verify the deterministic local viewer index
## Override VIEWER_CORPUS/VIEWER_INDEX for an explicitly restored Wikipedia corpus.
VIEWER_CORPUS ?= ../../tests/fixtures/retrieval/corpus
VIEWER_INDEX ?= ../../.retrieval/viewer-index.json
viewer-index:
	cd services/api && uv run --no-sync python -m app.retrieval.viewer_index \
		--corpus $(VIEWER_CORPUS) \
		--index $(VIEWER_INDEX)

## viewer-api: prepare the index, then serve the loopback retrieval API
viewer-api: viewer-index
	cd services/api && VIGILANTE_CORPUS_MANIFEST=$(VIEWER_CORPUS)/manifest.json \
		VIGILANTE_CORPUS_INDEX=$(VIEWER_INDEX) \
		uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log

## viewer-web: build the static viewer and serve it with the fixed same-origin proxy
viewer-web:
	cd apps/web && npm run build
	cd apps/web && node scripts/viewer-proxy.mjs
