SHELL := /bin/bash

# Next.js telemetry stays disabled for every target in this file.
export NEXT_TELEMETRY_DISABLED := 1

.PHONY: setup check python-checks web-checks exchange retrieval-demo retrieval-eval retrieval-eval-real viewer-index viewer-api viewer-web ranking-setup ranking-fetch ranking-smoke ranking-index ranking-prepare ranking-train ranking-reload ranking-freeze ranking-eval verifier-fetch verifier-smoke verifier-prepare verifier-train verifier-calibrate verifier-reload verifier-freeze verifier-eval

## setup: install locked dependencies for both runtimes (requires network once)
setup:
	cd services/api && uv sync --locked
	cd apps/web && npm ci

## check: run every offline quality gate; all must exit zero
check: python-checks web-checks exchange ranking-smoke verifier-smoke conversation-smoke \
	conversation-v2-smoke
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

## Phase 04 neural ranking (see docs/neural-ranking.md). ranking-setup installs the
## optional dependencies; `make setup` removes them again. Model and data fetches
## are separate, explicit and limited to owner-approved artifacts.
RANKING_RUN = cd services/api && uv run --no-sync python -m app.neural_ranking.cli
RANKING_CORPUS ?= ../../data/retrieval-wikipedia
RANKING_CORPUS_KIND ?= wikipedia
RANKING_BACKEND ?= torch
DEVICE ?= auto
RANKING_ARGS ?=
RANKING_COMMON = --corpus $(RANKING_CORPUS) --corpus-kind $(RANKING_CORPUS_KIND) \
	--backend $(RANKING_BACKEND) --device $(DEVICE) $(RANKING_ARGS)

ranking-setup:
	cd services/api && uv sync --locked --group ranking

## ranking-fetch: ARTIFACT=dense_encoder|cross_encoder|training_triples
ranking-fetch:
	cd services/api && uv run --no-sync python ../../scripts/fetch_ranking_artifacts.py $(ARTIFACT)

## ranking-smoke: CPU-only fake end-to-end run; no models or optional dependencies
ranking-smoke:
	$(RANKING_RUN) smoke

ranking-index:
	$(RANKING_RUN) index $(RANKING_COMMON)

ranking-prepare:
	$(RANKING_RUN) prepare $(RANKING_COMMON)

ranking-train:
	$(RANKING_RUN) train $(RANKING_COMMON)

ranking-reload:
	$(RANKING_RUN) reload $(RANKING_COMMON)

ranking-freeze:
	$(RANKING_RUN) freeze $(RANKING_COMMON) --manifest $(or $(MANIFEST),../../.retrieval/ranking/run-manifest.json)

## ranking-eval: development by default; HELD_OUT=1 MANIFEST=path for the one final run
ranking-eval:
	$(RANKING_RUN) eval $(RANKING_COMMON) $(if $(filter 1,$(HELD_OUT)),--held-out --manifest $(MANIFEST))

## Phase 05 claim verifier (see docs/citation-verifier.md). Real stages need the
## optional dependencies (make ranking-setup) and owner-approved artifacts.
VERIFIER_RUN = cd services/api && uv run --no-sync python -m app.verification.cli

## verifier-fetch: ARTIFACT=nli_stock|vitaminc; refused unless approved
verifier-fetch:
	cd services/api && uv run --no-sync python ../../scripts/fetch_verification_artifacts.py $(ARTIFACT)

## verifier-smoke: offline fake end-to-end run; no models or optional dependencies
verifier-smoke:
	$(VERIFIER_RUN) smoke

verifier-prepare:
	$(VERIFIER_RUN) prepare

verifier-train:
	$(VERIFIER_RUN) train --device $(DEVICE)

verifier-calibrate:
	$(VERIFIER_RUN) calibrate --device $(DEVICE)

verifier-reload:
	$(VERIFIER_RUN) reload --device $(DEVICE)

verifier-freeze:
	$(VERIFIER_RUN) freeze

## verifier-eval: development by default; HELD_OUT=1 MANIFEST=path for the one final run
verifier-eval:
	$(VERIFIER_RUN) eval --device $(DEVICE) $(if $(filter 1,$(HELD_OUT)),--held-out --manifest $(MANIFEST))

## Phase 06 conversational engine (see docs/conversation.md). Real stages reuse
## the Phase 05 verifier read-only through its adoption record.
CONVERSATION_RUN = cd services/api && uv run --no-sync python -m app.conversation.cli

## conversation-smoke: offline fake end-to-end run; no models or optional dependencies
conversation-smoke:
	cd services/api && uv run --no-sync python -m app.conversation.smoke

conversation-calibrate:
	$(CONVERSATION_RUN) calibrate --device $(DEVICE)

conversation-freeze:
	$(CONVERSATION_RUN) freeze

## conversation-eval: the single untouched test run; refused after the lock
conversation-eval:
	$(CONVERSATION_RUN) eval-test --device $(DEVICE)

## conversation-e2e-dev: frozen 50-turn suite with fake adapters; a harness check
conversation-e2e-dev:
	$(CONVERSATION_RUN) eval-e2e

## conversation-e2e-real: frozen 50-turn suite with the approved local model and
## the Phase 05 verifier; needs VIGILANTE_VERIFIER_ADOPTION and
## VIGILANTE_CONVERSATION_MODEL (and VIGILANTE_CONVERSATION_ADOPTION when the
## conversation policy is adopted; otherwise the support gate stays disabled).
conversation-e2e-real:
ifndef VIGILANTE_VERIFIER_ADOPTION
	$(error set VIGILANTE_VERIFIER_ADOPTION to the Phase 05 adoption record)
endif
ifndef VIGILANTE_CONVERSATION_MODEL
	$(error set VIGILANTE_CONVERSATION_MODEL to the approved local model directory)
endif
	$(CONVERSATION_RUN) eval-e2e --real --device $(DEVICE)

## Phase 06B Stage A: the v2 evaluation pipeline (see docs/conversation-v2.md).
## Separate from every Phase 06 (v1) command; nothing here runs real inference.
CONVERSATION_V2_RUN = cd services/api && uv run --no-sync python -m app.conversation.v2.cli

## conversation-v2-smoke: offline synthetic rehearsal on disposable temp
## directories; safe in CI; no models, no real data, no research claims.
conversation-v2-smoke:
	$(CONVERSATION_V2_RUN) smoke

## conversation-v2-preflight: offline readiness checks for the private run
## root and the owner-approved independent backup destination.
conversation-v2-preflight:
	$(CONVERSATION_V2_RUN) preflight

## Real stages below: each refuses without its stage authorization
## environment variable, approved inputs, completed earlier stages and a
## valid backup receipt. Real inference is not authorized in Stage A, so
## calibration and evaluation accept synthetic rehearsal runs only.
conversation-v2-freeze:
	$(CONVERSATION_V2_RUN) freeze --run-id $(RUN_ID) \
	--calibration $(CALIBRATION) --test $(TEST) --signoff $(SIGNOFF)

conversation-v2-calibrate:
	$(CONVERSATION_V2_RUN) calibrate --run-id $(RUN_ID)

conversation-v2-evaluate:
	$(CONVERSATION_V2_RUN) evaluate --run-id $(RUN_ID)

conversation-v2-export-traces:
	$(CONVERSATION_V2_RUN) export-traces --run-id $(RUN_ID)

conversation-v2-import-labels:
	$(CONVERSATION_V2_RUN) import-labels --run-id $(RUN_ID) --labels $(LABELS)
