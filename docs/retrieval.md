# Vigilante retrieval (Phases 02-03)

Phase 02 adds reproducible lexical retrieval and terminal extractive answers on
top of the Phase 01 validation contract. Phase 03 adds a draft local transport
and an interactive evidence viewer over the same retrieval index; it does not
change ranking, judgments, answer semantics or the verified bundle contract.
Everything runs offline with the standard library only, except the one-time
acquisition of the pinned Wikipedia benchmark, which uses the public MediaWiki
API with explicit owner opt-in. This document is the complete reference: corpus
format, identity rules, ranking, the CLI, the evaluation methodology, both
benchmarks, provenance, and the Phase 03 viewer.

Answers produced by this phase are **unverified extracts**: lexical overlap does
not imply support, and no verifier exists yet. Retrieval output never enters the
verified claims contract; `ask` produces an internal draft record and the
retrieved passage is checked against the shared v1 bundle schema (as a
passage-only bundle with empty questions, claims and verdicts) before it is
returned.

## What exists now

- A corpus manifest format pinning every source by content digest and
  provenance (`services/api/app/retrieval/corpus.py`).
- Deterministic chunking into passages of 800 code points with 120 code points
  of overlap (`fixed-800-overlap-120-1`).
- BM25 ranking over Unicode word-run tokens with casefolding for scoring only
  (`bm25-k1.2-b0.75-1`), serialized as a sorted, byte-reproducible JSON index.
- Terminal commands: `build`, `search`, `ask`, `show`, `evaluate`, `demo`
  (`services/api/app/retrieval/cli.py`).
- Two frozen benchmarks, reported separately and never mixed:
  - Synthetic benchmark v2 (`synthetic-retrieval-v2`): 9 original sources in
    6 entity-level families, 38 questions. The v1 results are retained as
    historical only.
  - Real benchmark (`wikipedia-retrieval-v1`): 37 pinned English Wikipedia
    articles in 6 families across 3 subjects, 26 questions.
- An evaluation harness with entity-level family discipline, split-separated
  scoring, per-query failure recording, nDCG@10 / recall@10 / abstention /
  false-answer metrics, and warm search latency percentiles.

## Corpus manifest

A corpus is a directory containing `manifest.json` and the extracted text
files it references. The committed synthetic corpus lives in
`tests/fixtures/retrieval/corpus/`; the Wikipedia corpus is materialized
locally under `data/retrieval-wikipedia/` (outside Git) from
`benchmarks/wikipedia/manifest.json`. Each source record must contain:

| Field | Meaning |
| --- | --- |
| `source_id` | Stable identifier, must not contain `:` |
| `title` | Human-readable title |
| `revision` | Pin of the source revision (e.g. a MediaWiki `oldid`) |
| `source_url` | The pinned URL of this exact revision |
| `acquisition_method` | How the text was obtained |
| `acquired_at` | Acquisition timestamp (excluded from identity) |
| `attribution` | Who to credit for the text |
| `license_url` | Applicable license URL, or `null` |
| `redistribution` | `permitted`, `restricted` or `prohibited` |
| `raw_sha256` | SHA-256 of the raw acquired bytes |
| `extracted_sha256` | SHA-256 of the exact extracted UTF-8 text |
| `extractor_version` | Version of the extraction step |
| `chunker_version` | Must equal the runtime's `fixed-800-overlap-120-1` |
| `extracted_path` | Path of the extracted text relative to the manifest |
| `raw_path` | Optional raw file path (required when raw differs from extracted) |
| `notes` | Optional free text |

Rules enforced at load time:

- Duplicate `source_id`, missing fields, unknown fields, empty text, invalid
  UTF-8 and digest drift are rejected with actionable messages.
- The canonical `source_text` is the exact pinned extracted UTF-8 text, never
  normalized after extraction.
- `snapshot_id` is derived from the sorted stable manifest fields
  (`source_id`, `title`, `revision`, `source_url`, `acquisition_method`,
  `attribution`, `license_url`, `redistribution`, `raw_sha256`,
  `extracted_sha256`, `extractor_version`, `chunker_version`, plus the manifest
  version), excluding timestamps, local paths, notes and the ID itself.
- Passage IDs are `snapshot_id:source_id:start:end` with colon-free snapshot
  and source components and zero-based half-open code point offsets.

### Chunking

Windows of 800 code points advance by a stride of 680 (800 minus 120
overlap). The first window that reaches the end of the text is the last one.
Whitespace-only windows are skipped. Windows with exactly equal text inside
one source are deduplicated, keeping the earliest occurrence; distinct
sources are always preserved. Offsets count Unicode code points, so text
outside the BMP is handled correctly.

## Ranking

- Tokenizer `unicode-wordrun-casefold-1`: Unicode word runs (`\w+`),
  casefolded for scoring only; display text is never modified.
- Ranker `bm25-k1.2-b0.75-1`: BM25 over unique query terms with k1 = 1.2,
  b = 0.75 and `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`.
- Results are sorted by positive finite score descending, then passage ID
  ascending. `k` defaults to 10 and must be an integer in 1..100.
- The index is a small postings structure serialized as sorted JSON, written
  atomically (temp file plus rename). It contains no timestamps: building
  twice from the same corpus produces a byte-identical file.
- The index records the corpus manifest digest; `search`, `ask` and `show`
  require the manifest and reject a stale index.

## CLI

Run from `services/api` (or use the Makefile targets below). Every command
prints one JSON document. Exit codes: 0 success (an abstained answer is a
valid outcome), 1 data or integrity failure or an incomplete evaluation, 2
usage error.

```
# Build an index from a corpus directory
uv run python -m app.retrieval.cli build \
  --corpus ../../tests/fixtures/retrieval/corpus \
  --index ../../.retrieval/demo-index.json

# Rank passages: ranked IDs, scores, excerpts, URLs and offsets
uv run python -m app.retrieval.cli search \
  --index ../../.retrieval/demo-index.json \
  --manifest ../../tests/fixtures/retrieval/corpus/manifest.json \
  --query "When did Starlight Hill Observatory open?" --k 10

# Ask: top passage verbatim as a labeled unverified extract, or abstain
uv run python -m app.retrieval.cli ask \
  --index ../../.retrieval/demo-index.json \
  --manifest ../../tests/fixtures/retrieval/corpus/manifest.json \
  --question "When did Starlight Hill Observatory open?"

# Show: reopen the exact cited span and verify its digest
uv run python -m app.retrieval.cli show \
  --index ../../.retrieval/demo-index.json \
  --manifest ../../tests/fixtures/retrieval/corpus/manifest.json \
  --passage-id "<passage id from ask>"

# Evaluate: frozen questions and judgments, report written to --report.
# Score development first, then the single held-out run.
uv run python -m app.retrieval.cli evaluate \
  --corpus ../../tests/fixtures/retrieval/corpus \
  --questions ../../tests/fixtures/retrieval/questions.json \
  --judgments ../../tests/fixtures/retrieval/judgments.json \
  --report ../../.retrieval/eval-report.json --splits development
```

Make targets (all paths are explicit local overrides):

```
make retrieval-demo        # offline synthetic example: known question opens the
                           # exact source; zero-overlap question abstains
make retrieval-eval        # synthetic benchmark, defaults below; override with
                           # make retrieval-eval CORPUS=... QUESTIONS=... \
                           #   JUDGMENTS=... REPORT=... SPLITS=...
make retrieval-eval-real   # Wikipedia benchmark via data/retrieval-wikipedia
```

`retrieval-eval` defaults to the committed synthetic fixtures and writes
`.retrieval/eval-report.json`; `retrieval-eval-real` evaluates the locally
acquired Wikipedia snapshot and writes `.retrieval/real-eval-report.json`.
The two reports are separate and never substituted for each other; the
`--corpus-kind` label and the recorded input hashes keep them distinguishable.

## Evaluation methodology

Frozen inputs live in `tests/fixtures/retrieval/` (synthetic) and
`benchmarks/wikipedia/` (real):

- `questions.json` — per split at least 10 answerable questions and at least
  3 unanswerable controls. Controls may declare the `family` they reference.
- `judgments.json` — manual passage grades 0/1/2 with the rubric below, the
  corpus snapshot IDs, the source-to-family mapping, and a canonical SHA-256
  over the judgment content.

Judgment rubric (written before any ranking results were inspected):

- Grade 2: the passage alone contains the specific fact the question asks
  for; a reader could answer correctly from it.
- Grade 1: the passage is on the same subject and gives partial or related
  context but not the specific fact.
- Grade 0: the passage does not help answer the question.
- Unjudged passages count as grade 0 (unjudged-as-zero policy).

Discipline enforced by the code:

- **Families are entities or related article groups**, never broad subjects
  or individual filenames. The judgment file carries an explicit
  source-to-family mapping that must cover every corpus source exactly.
  A family never spans both splits — distinct document IDs of the same entity
  do not separate families — and a control linked to a family must sit in
  that family's split. Held-out scores therefore measure retrieval on
  unseen families.
- Development execution and held-out scoring are separate: the caller
  scores development first (`--splits development`) and held-out exactly
  once, after development only. All frozen inputs (split minimums, family
  coverage, judgment integrity, dangling IDs, positive judgments, snapshot
  IDs) are validated before any split runs. The ranker has no tunable
  parameters, so no tuning was performed and settings were frozen before
  the final held-out run.
- **Query-local retrieval or usage errors are recorded by question ID and
  the run continues**; the report exposes failed counts and metric
  denominators, is marked `incomplete`, and the CLI exits nonzero. Manifest
  and index integrity failures remain fatal.
- Metrics: mean nDCG@10 over answerable questions (gain `2^rel - 1`,
  discount `log2(rank + 1)`), recall@10, per-query results with the frozen
  question text, split and class plus miss lists, abstention rates
  separately for answerable and unanswerable classes, and false answers
  (answering an unanswerable control, or answering an answerable question
  with a passage judged 0 or unjudged).
- The report binds its inputs: benchmark version, canonical hashes of the
  frozen questions, judgments and family mapping, and the corpus manifest
  digest.
- Latency: warm search p50/p95 over five timed repeats per query after one
  warmup, excluding index load and answer generation, with hardware, index
  size, build time and counts recorded.
- Failures are preserved in the report. No quality threshold is asserted.

## Results

Numbers below were produced by the commands shown; reports live outside Git
under `.retrieval/`. The synthetic benchmark v2 replaced v1 (which grouped
by document rather than entity); v1 results (dev nDCG 0.888, held 0.973)
are historical only and not comparable.

### Synthetic benchmark v2 (`synthetic-retrieval-v2`)

9 sources, 6 families (3 development, 3 held-out), 28 passages.
Development: 20 answerable + 5 controls. Held-out: 10 answerable + 3
controls, all over held-out entities unseen in development.

| Split | nDCG@10 | Recall@10 | Abstain (answerable) | Abstain (unanswerable) | False answers (ans. / unans.) |
| --- | --- | --- | --- | --- | --- |
| development | 0.9284 | 1.000 | 0.000 | 0.200 | 2 / 4 |
| held_out | 0.8909 | 1.000 | 0.000 | 0.333 | 2 / 2 |

Warm search p50 0.023 ms / p95 0.029 ms (190 samples, 28-passage index).

### Real benchmark (`wikipedia-retrieval-v1`)

37 pinned articles, 6 families (3 development, 3 held-out), 2180 passages,
25.6 MB index, build ~0.1 s. Development: 10 answerable + 3 controls.
Held-out: 10 answerable + 3 controls, over unseen families.

| Split | nDCG@10 | Recall@10 | Abstain (answerable) | Abstain (unanswerable) | False answers (ans. / unans.) |
| --- | --- | --- | --- | --- | --- |
| development | 0.6648 | 0.750 | 0.000 | 0.000 | 5 / 3 |
| held_out | 0.5859 | 0.750 | 0.000 | 0.000 | 6 / 3 |

Warm search p50 1.08 ms / p95 1.37 ms (130 samples) on macOS arm64
(Apple M3 Max). Development was scored first; the ranker was frozen before
the single held-out run; no tuning was performed.

Honest findings on real data: recall@10 drops to 0.75 because long articles
push gold passages below rank 10 (e.g. the Snowdon gauge fact sits 12,920
code points into its article); every unanswerable control is answered
because stopword overlap always yields a positive BM25 score, so the
extractive baseline cannot abstain on real corpora without a threshold; and
roughly half the answerable questions are answered from a passage not judged
positive even when the gold passage is retrieved. Miss examples:
`dev-mars-moons` and `held-spermwhale-diet` (gold passage outside the top
10), `held-snowdon-gauge` (gold at rank > 10), `dev-parrotfish-diet`
(nDCG 0.264). No quality threshold is asserted; these numbers are the
un-tuned lexical baseline.

## Real-data acquisition (Wikipedia)

Acquired with explicit owner opt-in; see `benchmarks/wikipedia/README.md`
for the full provenance. Summary:

- 37 articles pinned to permanent revision URLs (`oldid`), fetched through
  the public MediaWiki API (`action=parse&prop=wikitext` for raw,
  `action=query&prop=extracts&explaintext` for the plain-text extract,
  extractor version `wikipedia-textextracts-1`).
- Rights verified before use: English Wikipedia text is CC BY-SA 4.0,
  attribution "Wikipedia contributors", redistribution decision `restricted`
  — article content and the built index stay outside Git under
  `data/retrieval-wikipedia/` (gitignored). Only the manifest, questions and
  judgments are committed.
- The acquisition script separates three modes: local offline verification
  (default), pinned restoration (`--restore`, network, fetches only the
  exact recorded revisions from the read-only tracked manifest, verifies
  both byte hashes before promoting anything, promotes atomically per file
  so a destination is never a partial copy, preserves the existing corpus
  on failure, never re-pins, and is idempotent — a repeat run with valid
  files fetches nothing), and intentional new-benchmark creation
  (`--bootstrap`, local manifest only; the tracked manifest is never
  written implicitly, only with the explicit `--write-tracked-manifest`
  flag, which invalidates the frozen judgments).
- Restoration was proven from an empty directory: the restored corpus is
  byte-identical to the original (74 files), the local manifest is a byte
  copy of the tracked authority, the rebuilt index matches the pinned
  SHA-256 `1fa64280d74e0024039c4d28209e00231e414c22fd7668af01970ce78cd7dc2b`
  (37 sources, 2,180 passages), and a development-only evaluation with the
  restored files reproduced the frozen development metrics exactly.
- No paid services, credentials, model downloads or publishing.

## Limitations and technical debt

- Lexical overlap does not imply support; BM25 has no notion of entailment.
  On the real corpus every unanswerable control is answered (stopword
  overlap yields positive scores), so abstention is 0 there; abstention only
  triggers on zero matching terms or no positive hit.
- Long documents push gold passages below rank 10 (recall@10 0.75 on the
  real corpus); no passage re-ranking or windowing beyond the fixed chunker.
- The optional local-generator comparison is not run: no approved local
  generator exists. Opting in requires separate model approval; there is no
  automatic model installation, API key use or remote fallback.
- The index stores full source text per source and per-passage text
  (25.6 MB for the Wikipedia corpus); acceptable for evaluation, not
  designed to scale.
- Only English word runs are tokenized; no stemming, synonyms or
  cross-lingual handling.
- Judgments cover the frozen question set only; the unjudged-as-zero policy
  means unjudged retrieved passages count against nDCG.

## Phase 03 viewer and draft transport

The viewer is a local demonstration, not a verification claim. It keeps the
Phase 02 retrieval behavior unchanged and exposes only the top extractive
answer plus one top citation from the live API. The draft transport contract
lives in `contracts/retrieval/v1/transport.schema.json`; its README and golden
synthetic examples are shared by the Python and web tests.

### Local corpus and startup

The default viewer uses the committed synthetic corpus. Use Node 22 for the
web commands. From the repository root:

```
make viewer-index          # build, reload and verify .retrieval/viewer-index.json
make viewer-api            # terminal 1: prepare the index and serve 127.0.0.1:8000
make viewer-web            # terminal 2: build the static viewer and serve 127.0.0.1:3000
```

`viewer-api` sets `VIGILANTE_CORPUS_MANIFEST` and `VIGILANTE_CORPUS_INDEX` for
one API process. The API loads that index once and never rebuilds it during a
request. The web target serves `apps/web/out` through a fixed loopback proxy;
only `/api/v1/ask` (POST) and `/api/v1/evidence` (GET) reach the API. It does not
accept a user-controlled upstream, log request queries or add shared caching.
The proxy completes a normal stream exactly once. If the upstream aborts, errors,
or closes after headers without its terminal event, the proxy destroys the
downstream response instead of appending JSON or synthesizing a result; a
pre-header failure remains the safe `502`, and a client disconnect cancels the
upstream request. The browser therefore reports an interruption and can retry.

For an explicitly restored local Wikipedia corpus, override both paths; the
targets still prepare and verify the index and do not download or fall back to
another corpus:

```
make viewer-api \
  VIEWER_CORPUS=../../data/retrieval-wikipedia \
  VIEWER_INDEX=../../.retrieval/viewer-wikipedia-index.json
make viewer-web
```

Restore that corpus separately with the documented acquisition command if
needed. A missing, stale or malformed index leaves `/health` and `/v1/validate`
working, but `/v1/ask` and `/v1/evidence` return a safe `503`. Rebuild the index
with `make viewer-index` and restart the API process.

### Transport behavior

`POST /v1/ask` accepts only a JSON object with one `question` string, trimmed to
1-500 Unicode code points. The response is UTF-8 NDJSON with a `started` event
containing the active corpus identity, then exactly one `result` or `error`
event. The result is either an answered extractive answer with one citation and
the unverified notice, or an abstention with `answer: null` and no citations.
The cited span is reopened through the existing `show` path before it is
returned; no token streaming, uncited text or lower-ranked evidence is added.
The blocking retrieval work runs off the event loop.

`GET /v1/evidence?passage_id=...` resolves the full passage ID in the active
index, verifies the offsets and text digest against the canonical source, and
returns the exact text plus at most 200 code points of before/after context. It
never returns a whole source object, filesystem path or traceback. Malformed
input is `422`, an unknown passage is `404`, corrupt indexed evidence is `409`,
and unavailable retrieval is `503`; errors use stable codes and safe messages.

### Viewer states and failure handling

The page distinguishes idle, requesting, answered, abstained, interrupted and
failure states. An abstention means no positive lexical match; it is not an
outage and is never rendered as a generated summary. A dropped or malformed
stream never leaves a partial final answer, and retry preserves the submitted
question. Superseded requests and late evidence callbacks are ignored by request
and selection tokens. Changing a citation clears the previous highlight.

The evidence panel shows a source title and the full passage ID. Its
"Exact text match" label appears only after the browser rebuilds the canonical
passage ID from the returned snapshot, source and safe integral half-open
offsets, matches it to both the selected citation and the returned record, and
checks the source identity, Unicode code-point span length, digest and text. A
mismatch suppresses the highlight and the exact-match label; it is not a
verified-claim badge. On mobile the evidence panel is full width, returns focus
to the citation button, and keeps the submitted question visible. Source links
are anchors only for absolute HTTP(S) URLs. The static `/fixture` page remains
the separate annotated-example page, never live verification. The unlinked
`/viewer-fixture` route is a labeled static test fixture with two citations at
different offsets of one synthetic article; it exercises rendered markup
without changing the live single-citation transport.

### Limits

The transport is a draft with one question at a time, one top answer and no
verifier. It does not provide authentication, rate limiting, public deployment,
shared storage or production observability. Synthetic screenshots and fixtures
prove the UI and transport behavior only, not factual support.
