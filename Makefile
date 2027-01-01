UV := uv
PYTHON := $(UV) run --frozen --no-sync python
NPM := npm --prefix web

.PHONY: setup api web test test-contracts test-api test-web check build

setup:
	$(UV) sync --frozen
	$(NPM) ci --no-audit --no-fund

api:
	$(UV) run --frozen --no-sync uvicorn api.main:app --host 127.0.0.1 --port 8000

web:
	$(NPM) run dev

test: test-contracts test-api test-web

test-contracts:
	$(UV) run --frozen --no-sync pytest -q tests/test_contract.py
	$(NPM) run test:contracts
	$(PYTHON) -m scripts.check_roundtrip

test-api:
	$(UV) run --frozen --no-sync pytest -q tests/test_api.py

test-web:
	$(NPM) run test:web

check:
	$(UV) run --frozen --no-sync ruff format --check api tests scripts
	$(UV) run --frozen --no-sync ruff check api tests scripts
	$(UV) run --frozen --no-sync mypy api tests scripts
	$(NPM) run check

build:
	$(NPM) run build
