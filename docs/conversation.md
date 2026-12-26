# Conversational answer engine (Phase 06)

Vigilante answers follow-up questions using newly retrieved passages, shows
exact citations, and withholds every generated claim that its cited source
does not support. The extractive mode from Phase 02 remains available and
clearly unverified.

## Status

Implementation complete. The evidence aggregation policy (windows with a
contradiction veto) was calibrated on the frozen long-context calibration
split; the single untouched test run and the adoption decision are recorded
in the phase report. The mode is separately disabled by default: it serves
only when `VIGILANTE_CONVERSATION_ENABLED=1`, an adopted conversation policy
record exists, the Phase 05 verifier is adopted, and the local instruction
model is configured. A failed gate leaves automatic mode disabled and the
research outcome documented.

## Behavior

- Sessions are short-lived, in-memory and per-tab: opaque server-issued
  identity, explicit reset, 15 minute idle expiry, 20 turn limit, bounded
  history, no shared transcript cache. Question text never enters logs.
- Every answerable turn retrieves up to five passages afresh with BM25.
  A prior turn is never cited without current retrieval. Passages are mapped
  to stable per-turn handles (`h1`..`h5`); unknown or stale handles are
  refused, as are arbitrary URLs.
- Pronouns resolve only from the same session's history; an unresolvable
  pronoun asks for clarification. Explicit topic switches pass through
  untouched.
- Generation is local and deterministic (greedy decoding). The draft is
  structured: at most five atomic claims, each citing one current handle.
  Model output is validated field by field; generated URLs, offsets, verdicts
  or hidden instructions are rejected, composite claims are withheld, and
  there is no uncited free-form fallback. Source text is delimited data in
  the prompt, never instructions.
- Each claim is rechecked independently against its cited passage: the
  passage is split into deterministic sentences, bounded adjacent-sentence
  windows are selected by lexical claim coverage, and every window is scored
  by the Phase 05 verifier. Explicit contradiction in any window vetoes
  support; incomplete scoring is unavailable, not insufficient; otherwise a
  claim is approved only above the calibrated threshold. Nothing below the
  gate is ever shown: the terminal event carries only approved claims,
  numbered citations and withheld counts.
- The transport is [`contracts/conversation/v1`](../contracts/conversation/v1).
  The web viewer lives at `/conversation`; `/conversation-fixture` is a
  hand-written synthetic demo that calls no API.

## Evidence aggregation research

The Phase 05 diagnostic found only 20/103 verbatim sentences approved inside
long passages (103/103 alone; 0/35 with the year changed). Phase 06 does not
retune the verifier. It adds the sentence-window layer and compares three
premise strategies on identical pairs from two frozen original suites (120
calibration, 120 test pairs; 40 per label per split; grouped by article
family; mandatory wrong-date and negation controls in the test split).

- Calibration fits the threshold on the calibration split only; the Phase 05
  threshold of 0.87 is never inherited.
- The gate for automatic mode: support precision at least 95%, false
  approvals at most 5% of non-supports, at least 30 approvals, zero approvals
  on mandatory wrong-date and negation controls, and supported recall
  strictly better than the full-passage baseline.
- The single test run is locked before it starts; a second run is refused.
  A failed gate is reported honestly and automatic mode stays disabled.

Outputs stay under the ignored `data/conversation/` directory:
`calibration-report.json`, `run-manifest.json`, `heldout.lock`,
`scored.lock`, `reports/evaluation-test.json`, `reports/e2e-*`, and
`adoption.json` when the gate passes.

## End-to-end evaluation

`benchmarks/conversation/e2e/turns.json` freezes 50 turn identities with
recorded setup histories and human-authored expectations: 15 direct, 10
contextual follow-ups, 5 topic switches, 5 ambiguous or missing-evidence, 5
conflicting or altered-fact, 5 outage or interruption, and 5 fresh-session
isolation cases. The runner saves the identical draft before verification
and the terminal event after it, reports answer correctness, approved-claim
support precision, supported reference-fact recall, citation precision and
recall with explicit numerators and denominators, coverage, abstention by
class, false approvals, leakage, stage p50/p95, memory, device and versions.
Outage cases are synthetic failure tests, reported separately from real
quality results. Human review is required for correctness and support;
unknowns are not passes, and the held-out scoring is never repeated to
optimize.

## Commands

```
make conversation-smoke                  # offline, fake adapters, no downloads
make conversation-e2e-dev                # frozen 50-turn suite, fake adapters
make conversation-e2e-real               # frozen suite, real local model and verifier
make ranking-setup                       # optional torch and transformers
make conversation-calibrate              # real verifier, calibration split
make conversation-freeze                  # freeze inputs and take the lock
make conversation-eval                    # the single untouched test run
```

The real end-to-end run uses the local instruction model on the M3 Max
(MPS). The model directory stays outside Git under
`data/conversation/models/` and is pinned by revision with verified file
hashes. `make conversation-e2e-real` requires `VIGILANTE_VERIFIER_ADOPTION`
(the Phase 05 adoption record, reused read-only) and
`VIGILANTE_CONVERSATION_MODEL` (the approved model directory). It reads
`VIGILANTE_CONVERSATION_ADOPTION` when a conversation policy is adopted;
without an adopted policy the frozen selection runs with the support gate
disabled, so no claim is automatically approved and every answerable turn
abstains until human review.

## Enabling the endpoint

Only after the aggregation policy is adopted. Serving requires the complete
evidence chain to agree (corrections r01 and r02): the adoption record, the
frozen run manifest, both single-use locks, the passing test report and the
calibration report; one finite threshold reconciled across all of them; the
matching selection settings within bounds; complete gate counts with
precision, false-approval rate, minimum approvals, the measured-baseline
recall gain and the mandatory-control set recomputed independently at load
time; and the verifier identity and temperature. The
runtime resolves the one Phase 05 approved verifier and reuses it; anything
missing, stale or mismatched fails closed:

```
cd services/api
VIGILANTE_CONVERSATION_ENABLED=1 \
VIGILANTE_CONVERSATION_ADOPTION=/absolute/path/to/data/conversation/adoption.json \
VIGILANTE_CONVERSATION_MODEL=/absolute/path/to/data/conversation/models/qwen2.5-1.5b-instruct \
VIGILANTE_VERIFIER_ENABLED=1 \
VIGILANTE_VERIFIER_ADOPTION=/absolute/path/to/data/verification/adoption.json \
VIGILANTE_CORPUS_MANIFEST=... VIGILANTE_CORPUS_INDEX=... \
uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Without any of these the endpoint returns `503` and the extractive surface is
unchanged. There is no global default switch. To roll back, unset the flag.

## Human review packet

`python -m app.conversation.cli review-packet` builds the offline human
review packet from saved outputs only: the frozen turn identities, the saved
drafts, the citation-to-passage mapping with exact cited evidence, the
terminal decisions and missing-data flags. Every turn ID maps to exactly one
disposition. Answer correctness and claim support need paired human judgment;
no automated proxy labels are used, and a disabled gate cannot measure an
enabled-policy effect. When the traces are missing the packet is still
written with every turn marked blocked and the missing inputs requested.
Historical results are labelled accurately in
`docs/conversation-corrections-r01.md`.

## Limitations

- One claim is checked against one cited passage; evidence spread across
  passages still reads as insufficient.
- Pronoun resolution is a deterministic heuristic: it resolves by retrieval
  with the previous question's significant terms and asks for clarification
  rather than guessing.
- The verifier and the aggregation policy can both be wrong; the gate
  targets are pilot criteria on synthetic long-context material, not
  guarantees.
- The local generator is a 1.5B instruction model: drafts are simple, and
  malformed drafts are rejected rather than retried.
- The endpoint is local only, with no authentication or rate limiting, and
  sessions live only in process memory.
