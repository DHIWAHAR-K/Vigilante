# Vigilante

Vigilante checks generated claims against cited evidence. Phase 01 delivered the
engineering foundation: a shared validation contract, semantic validators in two
runtimes, a minimal API and a static web fixture page. Phase 02 adds reproducible
lexical retrieval and terminal extractive answers over a pinned corpus. Phase 03
adds a local draft transport and an interactive evidence viewer over the same
retrieval behavior. Phase 05 adds the claim-verification pipeline, API and
interface; **claim checking is disabled by default**. A local run passed its
adoption criteria, but the checkpoint is not in Git and misses much support in
long passages ([results](docs/citation-verifier.md#results)). There is no live
search, chat, accounts or deployment. Retrieval
answers are labeled unverified extracts: lexical overlap does not imply support.

## Actual capabilities

- One strict JSON Schema draft 2020-12 bundle (`contracts/v1/bundle.schema.json`)
  shared by both runtimes, describing questions, passages, claims and verdicts with
  snake_case keys and `schema_version: "1"`.
- Semantic validation beyond the schema, implemented independently in Python
  (`services/api`) and TypeScript (`apps/web`): stable passage IDs
  (`snapshot_id:source_id:start:end` with colon-free components), identical source
  metadata per snapshot/source pair, zero-based half-open Unicode code point offsets
  with exact slice equality, reference resolution, exactly one verdict per cited
  pair, and answered/abstained status rules. Offset tokens may use any integral
  JSON number form (`27`, `27.0`, `2.7e1`); passage IDs always use the canonical
  integer spelling, and source identity is the `(snapshot_id, source_id)` pair.
- Stable error codes and JSON Pointer paths, without echoing payloads:
  `E_PARSE`, `E_VERSION`, `E_SCHEMA`, `E_NONFINITE`, `E_DUPLICATE_ID`,
  `E_PASSAGE_ID`, `E_SOURCE_MISMATCH`, `E_OFFSETS`, `E_SLICE`, `E_UNRESOLVED_REF`,
  `E_EXTRA_VERDICT`, `E_DUPLICATE_VERDICT`, `E_MISSING_VERDICT`, `E_STATUS`.
- `GET /health` and `POST /v1/validate` (200 with the unchanged bundle, or 422 with
  error code and path).
- A static fixture page (`/fixture`) rendering a claim, cited excerpt, annotation
  and abstention from shared fixture data, labeled "Fixture data, not model output".
  It renders at build time and never calls the API.
- A cross-runtime exchange check proving both runtimes accept the same bundles and
  reject every mutation with matching error categories.
- Phase 02 retrieval (see `docs/retrieval.md`): a pinned-corpus manifest format
  with content digests and provenance, deterministic 800/120 code point chunking,
  BM25 ranking (`bm25-k1.2-b0.75-1`) over Unicode word-run tokens serialized as a
  byte-reproducible JSON index, CLI commands `build` / `search` / `ask` / `show` /
  `evaluate` / `demo`, extractive answers returned verbatim as labeled unverified
  extracts with citations that `show` can reopen and digest-verify, abstention on
  zero matching terms or no positive hit, and two frozen evaluations reported
  separately: a synthetic benchmark v2 (entity-level families, 38 questions) and
  a real pinned-Wikipedia benchmark (37 articles across three subjects and six
  families, acquired via the public MediaWiki API with explicit opt-in; content
  and indexes stay outside Git). The evaluation enforces entity-level family
  disjointness across splits, validates all frozen inputs before scoring,
  separates development from a single held-out run, records query-local
  failures without stopping the run, and reports nDCG@10, recall@10,
  abstention rates by class, false answers, misses and warm p50/p95 latency.
  The optional local generator comparison was not run because no generator is
  approved.
- Phase 03 viewer and draft transport (see `docs/retrieval.md` and
  `contracts/retrieval/v1/README.md`): a focused question form over the existing
  retrieval backend, a named active corpus, a visible unverified-extract label,
  numbered citation buttons and a responsive evidence panel. The backend serves
  one-question NDJSON from `/v1/ask` and exact, digest-verified passage context
  from `/v1/evidence`; a fixed same-origin local proxy exposes those paths to the
  statically exported web app. The viewer distinguishes abstention from outages,
  keeps partial stream failures out of the final answer, and shows "Exact text
  match" only after reconciling the cited passage identity, offsets, digest and
  text. The separate `/fixture` page remains annotated fixture data, never live
  verification.

- Phase 05 claim checking (see `docs/citation-verifier.md`): a disabled-by-default
  `POST /v1/verify` with a versioned contract, a "Check a claim" action on a
  reopened passage, a synthetic `/verifier-fixture` demo and an offline
  research pipeline (`make verifier-smoke`). The adopted checkpoint is local.

- Phase 06 conversation (see `docs/conversation.md`): a separately disabled
  `POST /v1/conversation/turn` with per-tab sessions, fresh retrieval per
  turn, deterministic local claim generation and sentence-window evidence
  aggregation with a contradiction veto; a `/conversation` viewer, a synthetic
  `/conversation-fixture` demo, frozen long-context suites and a frozen
  50-turn end-to-end evaluation (`make conversation-smoke`,
  `make conversation-e2e-dev`, and `make conversation-e2e-real` for the
  owner-approved local model run). Corrections r01 keep the baselines
  measured and out of deployable selection, correct the end-to-end
  accounting (coverage separate from human-judged correctness), require the
  full serving evidence chain before the endpoint can enable, and add the
  offline human review packet (`python -m app.conversation.cli
  review-packet`); see `docs/conversation-corrections-r01.md`. Corrections
  r02 reconcile one threshold across the whole evidence chain, recompute
  the gate at load time, and make run creation and scoring exclusive and
  non-destructive; see `docs/conversation-corrections-r02.md`.

## Structure

```
contracts/v1/bundle.schema.json   Shared JSON Schema draft 2020-12 bundle
contracts/retrieval/v1            Phase 03 draft transport schema and golden examples
services/api                      Python 3.12 API (FastAPI, uv, pytest, Ruff, mypy)
services/api/app/retrieval        Retrieval corpus, ranking, answers, evaluation, transport
apps/web                          Node 22 web app (Next.js, React, Ajv, ESLint, Prettier)
apps/web/src/components           Phase 03 evidence viewer and static test fixture
tests/fixtures/valid              Shared valid fixture (example.invalid sources)
tests/fixtures/invalid           One independent mutation per constraint + manifest
tests/fixtures/retrieval          Synthetic retrieval corpus, frozen questions, judgments
benchmarks/wikipedia              Real benchmark: manifest, questions, judgments (no content)
scripts/exchange.py               Cross-runtime exchange check
scripts/acquire_wikipedia.py      Pinned Wikipedia acquisition and verification
scripts/fetch_ranking_artifacts.py Approved model and training-data fetch
services/api/app/neural_ranking   Phase 04 research harness (not used by the API)
contracts/verification/v1         Phase 05 claim verification transport and examples
services/api/app/verification     Phase 05 verifier: data, policy, evaluation, endpoint
contracts/conversation/v1         Phase 06 conversation transport and golden examples
services/api/app/conversation     Phase 06 sessions, generation, aggregation, evaluation
benchmarks/conversation           Long-context suites, settings and the 50-turn suite
benchmarks/verification           Verifier settings, artifact ledger and challenge suite
benchmarks/ranking                Versioned ranking settings, schema and artifact ledger
docs/retrieval.md                 Retrieval, evaluation and Phase 03 viewer reference
Makefile                          setup / check / retrieval targets / viewer targets
```

## Setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/), Node 22 with npm, a
CPU-only machine (developed and verified on an Apple M3 Max MacBook Pro). `uv` will
use its own managed Python 3.12 if the system does not provide one.

```
make setup
```

Installs locked dependencies for both runtimes (`uv sync --locked`,
`npm ci`). The offline checks and retrieval demo need no configuration,
credentials or environment variables. The local viewer needs both explicit
corpus paths; its make targets set them for one API process. See `.env.example`
for the names and `docs/retrieval.md` for the synthetic and optional Wikipedia
workflow. Next.js telemetry is disabled and no remote fonts are used.

## Checks

```
make check
```

Runs every offline gate after setup; all must exit zero:

- Python: `ruff format --check`, `ruff check`, `mypy` (strict), `pytest`
- Web: Prettier check, ESLint, `tsc --noEmit`, Node test runner, `next build`
  (static export to `apps/web/out`)
- Cross-runtime exchange: both runtimes validate every fixture and agree on
  every rejection category

## Retrieval demo and evaluation

```
make retrieval-demo        # offline synthetic example: known question opens the
                           # exact source, zero-overlap question abstains
make retrieval-eval         # synthetic benchmark (explicit path overrides:
                           # CORPUS=, QUESTIONS=, JUDGMENTS=, REPORT=, SPLITS=)
make retrieval-eval-real    # pinned Wikipedia benchmark (first restore it:
                           # python3 scripts/acquire_wikipedia.py --restore)
```

See `docs/retrieval.md` for the corpus format, ranking contract, exact CLI
commands, evaluation methodology, both result tables and provenance, and
`benchmarks/wikipedia/README.md` for the real benchmark's rights record.

## Conversational engine (Phase 06)

Follow-up questions over the same corpus with per-tab sessions, fresh
retrieval on every answerable turn, deterministic local generation and
independent claim rechecks over bounded sentence windows. The mode is
separately disabled by default and serves only with an adopted aggregation
policy. `make conversation-smoke` and `make conversation-e2e-dev` run
offline with synthetic adapters; `make conversation-e2e-real` runs the frozen
suite with the approved local model and the Phase 05 verifier (the gate stays
disabled until a policy is adopted). See `docs/conversation.md`.

## Neural ranking research (Phase 04)

An offline-by-default harness compares BM25, dense, fused and cross-encoder
orderings on the frozen benchmark and fine-tunes a copy of the reranker. It does
not change the API, viewer or default ranker. `make ranking-smoke` runs a fake,
model-free end-to-end check; real runs need the optional dependencies and
owner-approved artifacts. See `docs/neural-ranking.md`.

## Interactive evidence viewer

The default synthetic viewer needs two terminals and Node 22:

```
make viewer-api        # terminal 1: prepare the verified index, then serve the API
make viewer-web        # terminal 2: build the static viewer and serve the local proxy
```

Open http://127.0.0.1:3000. `make viewer-index` is also available when only the
deterministic index preparation and verification are wanted. The viewer names
the active corpus and distinguishes an abstention from an outage. Answers remain
unverified extracts; the evidence panel verifies only that the cited passage was
reopened exactly. The fixed proxy exposes only `/api/v1/ask`,
`/api/v1/evidence` and `/api/v1/verify`, and reports a dropped upstream stream as an interruption
rather than a partial answer.

The optional local Wikipedia corpus requires an explicitly restored local
corpus and both path overrides; there is no automatic download or fallback:

```
make viewer-api \
  VIEWER_CORPUS=../../data/retrieval-wikipedia \
  VIEWER_INDEX=../../.retrieval/viewer-wikipedia-index.json
make viewer-web
```

A missing, stale or malformed index leaves `/health` and `/v1/validate` working
but makes retrieval return `503`; rebuild with `make viewer-index` and restart
the API. See `docs/retrieval.md` for the transport, browser states and failure
recovery. The labeled `/viewer-fixture` route is static test-only data with two
citations from one synthetic article and is not linked from the live viewer.

## Running the API

```
cd services/api
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Without retrieval configuration this serves only the unchanged health and
validation paths; `/v1/ask` and `/v1/evidence` return `503`. Use
`make viewer-api` from the repository root for the configured viewer API.

Smoke paths from another shell at the repository root:

```
curl http://127.0.0.1:8000/health
# {"status":"ok"}

curl -X POST http://127.0.0.1:8000/v1/validate \
  -H 'content-type: application/json' \
  --data @tests/fixtures/valid/observatory.json
# 200 with the unchanged bundle

curl -X POST http://127.0.0.1:8000/v1/validate \
  -H 'content-type: application/json' \
  --data @tests/fixtures/invalid/missing-passage.json
# 422 {"error":{"code":"E_UNRESOLVED_REF","path":"/claims/2/passage_ids/0"}}
```

Run `python -m app.cli <bundle.json>` for the same validation without the HTTP layer.

## Running the web app

```
cd apps/web
npm run build      # static export to out/
```

The static build alone has no API proxy. Use `make viewer-web` for the live
viewer; after a build, `out/fixture.html` remains a standalone annotated fixture
page that needs no server and no API.

## Limitations

- Phase 01 validates annotated examples only; verdicts are fixture data, not model
  output.
- Phase 02/03 retrieval answers are extractive and unverified: lexical overlap
  does not imply support. The Phase 05 verifier has no approved checkpoint.
- The viewer exposes only one top extractive answer and one top live citation.
  It is local-only, needs an explicitly prepared index, and does not provide
  authentication, rate limiting, deployment or production observability.
- "Exact text match" confirms only that the cited passage was reopened exactly;
  it is not a claim-support verdict. The static `/viewer-fixture` route is
  labeled test-only data, not live output.
- On the real Wikipedia corpus the lexical baseline answers every unanswerable
  control (stopword overlap always scores positively) and reaches recall@10 of
  0.75 because gold passages in long articles fall below rank 10; see
  `docs/retrieval.md` for the honest numbers and miss examples.
- `source_text` embeds the original source inside each passage for offline
  checking; this is a fixture convenience, not a production storage decision.
- Wikipedia article content and the built indexes stay outside Git under
  `data/`; only provenance manifests, questions and judgments are committed.
- No authentication, rate limiting, deployment or observability yet.
