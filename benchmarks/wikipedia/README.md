# Wikipedia retrieval benchmark (real-data baseline)

A pinned English Wikipedia corpus for the Vigilante Phase 02 retrieval
evaluation, acquired with explicit owner opt-in for network access. This
directory commits only provenance metadata, questions and judgments; the
article content and the built index stay outside Git.

## Contents

- `manifest.json` — provenance for 37 pinned articles: permanent revision
  URLs (`...&oldid=<id>`), acquisition timestamps, attribution, license,
  redistribution decision, and raw/extracted SHA-256 digests.
- `questions.json` — frozen evaluation questions (`retrieval-questions-2`):
  10 development answerable, 10 held-out answerable, and 6 unanswerable
  controls (3 per split), each control optionally linked to the family it
  references.
- `judgments.json` — frozen manual 0/1/2 judgments
  (`retrieval-judgments-2`) with the rubric, corpus snapshot IDs, the
  source-to-family mapping, and an integrity hash.

## Families and splits

Families are related-article groups around one entity (not broad subjects,
not individual files) and never span both splits:

| Split | Families | Articles |
| --- | --- | --- |
| development | solar-system, coral-reefs, steam-locomotives | 19 |
| held_out | space-telescopes, marine-mammals, heritage-railways | 18 |

Held-out families are disjoint from development families, so held-out
scoring measures retrieval on unseen families.

## Rights

English Wikipedia text is licensed CC BY-SA 4.0 with attribution to
Wikipedia contributors. The recorded redistribution decision is
`restricted`: the text is used locally for evaluation and is not
redistributed in this repository. Only digests, revision URLs and
provenance are committed.

## Reproducing from a clean checkout

The tracked manifest is the read-only authority. The corpus is restored
locally with the pinned restoration mode — it fetches the exact recorded
revisions only, never resolves current revisions and never rewrites pins:

```
# 1. Restore the frozen corpus into data/retrieval-wikipedia
#    (network: public MediaWiki API, no credentials)
python3 scripts/acquire_wikipedia.py --restore

# 2. Verify locally (offline; any drifted or missing source is named)
python3 scripts/acquire_wikipedia.py

# 3. Evaluate (development first, then the single held-out run)
make retrieval-eval-real SPLITS=development
make retrieval-eval-real
```

Restore semantics:

- Files already present and matching the pinned digests are kept; a repeat
  run makes no network requests.
- Both the raw and extracted byte hashes are verified **before** anything is
  promoted; promotion itself is atomic per file (rename within the corpus
  directory), so a destination only ever holds the complete previous file
  or the complete verified new file, never a partial copy. On any failure
  (unavailable historical revision, digest drift, interrupted download, or
  a disk error during promotion) the run exits nonzero naming the affected
  source, the existing corpus is preserved, already promoted files remain
  complete and pin-verified, and the pins are never re-written; local
  verification after an interruption names what is missing and a further
  `--restore` resumes.
- The local `manifest.json` is a byte copy of the tracked authority, so
  snapshot IDs, passage IDs and judgments are exactly reproducible; a
  restored corpus yields the pinned index SHA-256
  `1fa64280d74e0024039c4d28209e00231e414c22fd7668af01970ce78cd7dc2b`
  (37 sources, 2,180 passages).
- `--data-dir` restores into any directory (for example an empty one, to
  prove reproducibility from scratch without touching existing data).
- If an exact historical extract can no longer be recovered, restoration
  reports blocked and asks for approval of a deterministic replacement
  benchmark; it never silently substitutes content or re-pins v1.

Bootstrap (`--bootstrap`) is intentional new-benchmark creation only: it
resolves current revisions and writes the **local** manifest. The tracked
`benchmarks/wikipedia/manifest.json` is never written implicitly — that
requires the explicit `--write-tracked-manifest` flag, which invalidates
the frozen passage IDs and judgments.

The acquisition script is polite (one request pair per article with a
pause), uses no paid services, downloads no models and publishes nothing.
The evaluation reports are written to `.retrieval/real-eval-report.json`
(outside Git) and are quoted in the pull request; synthetic results are
reported separately and never substituted.
