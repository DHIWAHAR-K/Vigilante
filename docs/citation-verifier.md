# Citation-faithfulness verifier (Phase 05)

The verifier asks one question: does this cited passage support this claim,
explicitly contradict it, or not contain enough to decide? It does not judge
whether the claim is true in general or whether it answers the question.

## Status

The offline pipeline, API, transport and interface are implemented. No model or
dataset has been acquired, so there is no trained checkpoint, no real metric and
no adoption record. `POST /v1/verify` returns `503` and the viewer shows no
support decision. Both artifact entries in
`benchmarks/verification/artifacts.json` are `approved: false`.

## Behavior

- Passage is the NLI premise and the claim is the hypothesis. Logit columns are
  mapped by class name; unknown, missing or duplicated classes fail closed.
- Labels are `supported`, `contradicted` and `insufficient`. Omission and partial
  support are `insufficient`.
- Nothing is truncated. A pair above 256 tokens is withheld as
  `overlength_evidence` and stays in end-to-end denominators.
- Support is approved only when `supported` is the argmax and its calibrated
  probability reaches the frozen threshold. Ties never resolve to support.
- The transport is described in
  [`contracts/verification/v1`](../contracts/verification/v1/README.md).

## Data rules

- Official VitaminC partitions are respected. Rows sharing a case, article or
  normalized pair form one group; a group spanning partitions is quarantined.
- Development groups are split between checkpoint selection (750) and
  calibration (750). Targets are 12,000 training and 1,500 test pairs, at most 20
  rows per group. An infeasible target stops the run.
- Wikipedia benchmark articles and questions, retrieval fixtures, probes and the
  challenge suite are excluded from training.
- `tests/fixtures/verification/probes.json` (18 original pairs) is for direction
  sanity and reload checks. `benchmarks/verification/challenge.json` (63 original
  pairs, 21 per class) is scored only in the held-out run and is never used to
  train, calibrate or choose.
- Whether the stock checkpoint saw overlapping text during pretraining is
  unknown.

## Selection, calibration and adoption

The checkpoint with the higher selection macro-F1 is chosen; ties keep stock.
A scalar temperature is fitted on calibration only. The gate searches 0.50 to
0.99 for the highest supported recall with false-approval rate at most 5%,
support precision at least 95% and at least 30 approvals; ties take the higher
threshold. With no feasible threshold, support badges stay disabled.

The checkpoint is adopted only if the single held-out run meets the same three
targets on the official test pairs and approves none of the mandatory wrong-date
challenge cases. These are pilot criteria, not guarantees. A rejected checkpoint
is reported as research-only and nothing is retuned against the failures.

## Commands

```
make verifier-smoke                      # offline, fake model, no downloads
make ranking-setup                       # optional torch and transformers
make verifier-fetch ARTIFACT=nli_stock   # refused until approved
make verifier-fetch ARTIFACT=vitaminc    # refused until approved
make verifier-prepare
make verifier-train                      # DEVICE=auto|mps|cpu
make verifier-reload                     # fresh process, 18 probes, 1e-5 tolerance
make verifier-calibrate
make verifier-freeze
make verifier-eval                       # development sets only
make verifier-eval HELD_OUT=1 MANIFEST=../../data/verification/run-manifest.json
```

The held-out command verifies every hash in the manifest, then creates a lock
before scoring. A second run is refused. Outputs, checkpoints and reports stay
under the ignored `data/verification/` directory.

## Enabling the endpoint

Only after adoption:

```
cd services/api
VIGILANTE_VERIFIER_ENABLED=1 \
VIGILANTE_VERIFIER_ADOPTION=/absolute/path/to/data/verification/adoption.json \
VIGILANTE_CORPUS_MANIFEST=... VIGILANTE_CORPUS_INDEX=... \
uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

The process loads the exact checkpoint named by the record, or stays
unavailable. One inference runs at a time with four queued, within a 10 second
deadline. A timed-out inference finishes in the background and holds its slot
until then. To roll back, unset the flag.

## Interface

After a citation is open, "Check a claim" accepts up to five claims, one per
line. The reader segments the draft; nothing is split automatically. A decision
appears only when the whole response matches the request, the reopened span, the
corpus digest, the policy version and an approved checkpoint. The approved
preview contains only supported statements and abstains when there are none.
`/verifier-fixture` is a hand-written synthetic demo that calls no API.

## Limitations

- One claim is checked against one passage; evidence spread across passages reads
  as insufficient.
- Claims must be atomic and segmented by the reader.
- VitaminC is Wikipedia revision text in English and may not transfer.
- The endpoint is local only, with no authentication or rate limiting.
