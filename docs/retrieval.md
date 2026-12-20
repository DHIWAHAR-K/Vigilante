# Vigilante retrieval (Phase 02)

Phase 02 adds reproducible lexical retrieval and terminal extractive answers on
top of the Phase 01 validation contract. Everything runs offline with the
standard library only. This document is the complete reference: corpus format,
identity rules, ranking, the CLI, the evaluation methodology, and the blocked
real-data gate.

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
- A frozen synthetic evaluation: 20 answerable questions (10 development,
  10 held-out), 6 unanswerable controls, manual 0/1/2 judgments made before any
  ranking run, nDCG@10 / recall@10 / abstention / false-answer metrics, and
  warm search latency percentiles.

## Corpus manifest

A corpus is a directory containing `manifest.json` and the extracted text
files it references. The committed synthetic corpus lives in
`tests/fixtures/retrieval/corpus/`. Each source record must contain:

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
valid outcome), 1 data or integrity failure, 2 usage error.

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

# Evaluate: frozen questions and judgments, report written to --report
uv run python -m app.retrieval.cli evaluate \
  --corpus ../../tests/fixtures/retrieval/corpus \
  --questions ../../tests/fixtures/retrieval/questions.json \
  --judgments ../../tests/fixtures/retrieval/judgments.json \
  --report ../../.retrieval/eval-report.json
```

Make targets:

```
make retrieval-demo   # offline synthetic example: known question opens the
                      # exact source; zero-overlap question abstains
make retrieval-eval    # run the frozen evaluation on the pinned snapshot and
                      # write .retrieval/eval-report.json
```

## Evaluation methodology

Frozen inputs live in `tests/fixtures/retrieval/`:

- `questions.json` — 20 answerable questions (10 development, 10 held-out)
  and 6 unanswerable controls (3 development, 3 held-out) over three subject
  families (observatory, reef, railway).
- `judgments.json` — manual passage grades 0/1/2 with the rubric below, the
  corpus snapshot IDs, and a canonical SHA-256 over the judgment content.

Judgment rubric (written before any ranking results were inspected):

- Grade 2: the passage alone contains the specific fact the question asks
  for; a reader could answer correctly from it.
- Grade 1: the passage is on the same subject and gives partial or related
  context but not the specific fact.
- Grade 0: the passage does not help answer the question.
- Unjudged passages count as grade 0 (unjudged-as-zero policy).

Discipline enforced by the code:

- Source families are disjoint across splits: a source judged for one split
  never appears in the other.
- Dangling passage IDs and answerable questions without a positive judgment
  are rejected; the judgment file's integrity hash is verified.
- The held-out split is evaluated once, after development only. The lexical
  ranker has no tunable parameters, so no tuning was performed.
- Metrics: mean nDCG@10 over answerable questions (gain `2^rel - 1`,
  discount `log2(rank + 1)`), recall@10, per-query results with miss lists,
  abstention rates separately for answerable and unanswerable classes, and
  false answers (answering an unanswerable control, or answering an
  answerable question with a passage judged 0 or unjudged).
- Latency: warm search p50/p95 over five timed repeats per query after one
  warmup, excluding index load and answer generation, with hardware, index
  size, build time and counts recorded.
- Failures are preserved in the report. No quality threshold is asserted.

Run `make retrieval-eval` and read `.retrieval/eval-report.json` for the
current numbers. Results are synthetic-corpus results; real-data results are
reported separately once the gate below is opened.

## Real-data gate (blocked)

The specification requires a bounded English Wikipedia sample of at least 30
articles across three subjects, pinned to exact revision URLs, with rights
checked before download or publication. Network acquisition requires explicit
opt-in, which has not been given, so this gate is **blocked** and reported as
blocked rather than substituting fixture scores.

Reproducible preparation instructions (to execute only after opt-in):

1. For each article, resolve the pinned revision URL
   `https://en.wikipedia.org/w/index.php?title=<title>&oldid=<oldid>` and
   fetch wikitext via the MediaWiki API
   (`action=parse&oldid=<oldid>&prop=wikitext`), recording `oldid`.
2. Save the raw wikitext under `raw/` and the extracted plain text under
   `extracted/` (both outside Git). Extraction is plaintext rendering of the
   wikitext with references and templates stripped; record the extractor
   version.
3. Record per source: acquisition method, timestamp, attribution
   (Wikipedia contributors), license URL
   `https://creativecommons.org/licenses/by-sa/4.0/`, and the redistribution
   decision. Wikipedia text is CC BY-SA 4.0; redistribution is permitted
   only with attribution and the same license, and the decision must be
   reviewed before committing any text.
4. Compute `raw_sha256` and `extracted_sha256`, then write manifest records
   and commit only the manifest, judgments and these instructions.

## Limitations and technical debt

- Lexical overlap does not imply support; BM25 has no notion of entailment.
  Controls that share only stopwords with the corpus are answered and show up
  as false answers. This is reported honestly, not thresholded away.
- Abstention happens only on zero matching terms or no positive hit; there
  is no calibrated confidence.
- The optional local-generator comparison is not run: no approved local
  generator exists. Opting in requires separate model approval; there is no
  automatic model installation, API key use or remote fallback.
- The index stores full source text per source and per-passage text, which
  duplicates content; acceptable at this corpus size, not designed to scale.
- Only English word runs are tokenized; no stemming, synonyms or
  cross-lingual handling.
