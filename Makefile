# Vigilante Phase 01 workspace commands.
# Requires: uv (https://docs.astral.sh/uv/) and Node (see .nvmrc).

SHELL := /bin/bash

PYTHON_API := uv --directory api run
NPM_WEB := npm --prefix web

API_HOST ?= 127.0.0.1
API_PORT ?= 8000
WEB_PORT ?= 5173

.PHONY: setup dev lint typecheck test check codegen codegen-check clean

## Install Python and Node dependencies from the lockfiles.
setup:
	uv sync --directory api --locked
	$(NPM_WEB) ci

## Run the API (port $(API_PORT)) and web app (port $(WEB_PORT)) together.
## Stop both with Ctrl-C.
dev:
ifndef VIGILANTE_ENV
	$(eval export VIGILANTE_ENV := development)
endif
	@trap 'kill 0' INT TERM; \
	$(PYTHON_API) uvicorn app.main:app --reload --host $(API_HOST) --port $(API_PORT) & \
	$(NPM_WEB) run dev -- --port $(WEB_PORT) & \
	wait

## Regenerate Python and TypeScript contract types from contracts/schema/v1.json.
## The datamodel-codegen timestamp header is stripped so output stays deterministic.
codegen:
	@$(PYTHON_API) datamodel-codegen \
		--input ../contracts/schema/v1.json --input-file-type jsonschema \
		--output app/contracts/v1.raw.py --output-model-type pydantic_v2.BaseModel \
		--target-python-version 3.13 --use-annotated --use-default-kwarg
	@grep -v '^#   timestamp:' api/app/contracts/v1.raw.py > api/app/contracts/v1.py
	@rm api/app/contracts/v1.raw.py
	@cd web && npx json2ts ../contracts/schema/v1.json src/contracts/v1.ts

## Fail if committed generated types differ from the schema source.
codegen-check:
	@$(PYTHON_API) datamodel-codegen \
		--input ../contracts/schema/v1.json --input-file-type jsonschema \
		--output /tmp/vigilante-contracts-check.raw.py --output-model-type pydantic_v2.BaseModel \
		--target-python-version 3.13 --use-annotated --use-default-kwarg
	@grep -v '^#   timestamp:' /tmp/vigilante-contracts-check.raw.py > /tmp/vigilante-contracts-check.py
	@diff -u /tmp/vigilante-contracts-check.py api/app/contracts/v1.py
	@cd web && npx json2ts ../contracts/schema/v1.json /tmp/vigilante-contracts-check.ts
	@diff -u /tmp/vigilante-contracts-check.ts web/src/contracts/v1.ts
	@echo "contract types are in sync with schema"

## Lint Python and TypeScript.
lint:
	$(PYTHON_API) ruff check .
	$(NPM_WEB) run lint

## Static type checks for Python and TypeScript.
typecheck:
	$(PYTHON_API) mypy .
	$(NPM_WEB) run typecheck

## Run the offline Python and TypeScript test suites.
test:
	$(PYTHON_API) pytest
	$(NPM_WEB) run test

## Run every quality gate, including schema drift detection.
check: lint typecheck test codegen-check

## Remove local build artifacts and caches.
clean:
	rm -rf api/.venv web/node_modules web/dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
