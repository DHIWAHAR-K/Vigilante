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

## Reproducing

```
# 1. Acquire the pinned articles (public MediaWiki API, no credentials)
python3 scripts/acquire_wikipedia.py            # verifies pinned digests
python3 scripts/acquire_wikipedia.py --bootstrap  # re-pins current revisions

# 2. Evaluate (development first, then the single held-out run)
make retrieval-eval-real SPLITS=development
make retrieval-eval-real
```

The acquisition script is polite (one request pair per article with a
pause), uses no paid services, downloads no models and publishes nothing.
Re-running the default mode verifies that every pinned revision still
yields the recorded digests and fails loudly on drift.

The evaluation reports are written to `.retrieval/real-eval-report.json`
(outside Git) and are quoted in the pull request; synthetic results are
reported separately and never substituted.
