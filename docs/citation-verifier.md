# Citation-faithfulness verifier (Phase 05)

The verifier asks one question: does this cited passage support this claim,
explicitly contradict it, or not contain enough to decide? It does not judge
whether the claim is true in general or whether it answers the question.

## Status

The pinned artifacts were approved by the owner on 2026-12-22 and one local run
completed. The fine-tuned checkpoint met the adoption criteria on the single
held-out run. The endpoint is still disabled by default and needs the local
checkpoint and adoption record, which are not in Git.

It is much weaker on this application's long passages than on the test data. See
[Results](#results) before enabling it.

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

## Consistency between calibration, test and serving

- `calibrate` records the policy version, settings hash, maximum length, the four
  prepared split hashes and both model revisions, and requires a training record
  that matches them. A receipt detects later edits to the fitted parameters.
- `reload` binds its evidence to the trained checkpoint revision, probe
  identities and tolerance. It removes any earlier result before running.
- `freeze` and the held-out run repeat the same preflight. Missing or changed
  inputs are refused before the one-shot marker is created.
- After the held-out run, `prepare`, `train`, `reload`, `calibrate` and `freeze`
  are refused.
- Serving reconciles the adoption record with `run-manifest.json`,
  `calibration.json`, `heldout.lock` and `reports/evaluation-held-out.json` in
  the same directory: model choice and revision, temperature, threshold,
  maximum length, policy version and the gate outcome including mandatory dates.
  Any gap gives `503`. Training data is not needed to serve.

These checks catch stale or mixed artifacts. They are not protection against
someone deliberately rewriting all of the local files. A code change that alters
decisions must also change the policy version, because serving does not hash code.

## Results

One seed, one epoch on an M3 Max (MPS), 11,998 training pairs, 89 seconds.
Fine-tuned selection macro-F1 was 0.767 against 0.583 for stock. Calibration fit
temperature 1.124 and threshold 0.87. Held-out test, 1,500 pairs:

| Metric | Fine-tuned | Stock | Lexical |
| --- | ---: | ---: | ---: |
| Macro-F1 | 0.781 | 0.544 | 0.324 |
| Support precision | 484/497 (97.4%) | no gate | no gate |
| False-approval rate | 13/750 (1.7%) | no gate | no gate |
| Missed support | 266/750 (35.5%) | 750/750 | 750/750 |

Stock and lexical had no calibration threshold meeting the criteria, so they
approve nothing. On the 63 original challenge pairs the fine-tuned model scored
macro-F1 0.83 and stock 0.85, and it made one false approval (19 approvals, 18
correct). None of the eight mandatory wrong-date cases was approved.

### Long passages

VitaminC passages are short (median 25 words in the test split). The retrieval
fixture passages are longer (median about 125 words). A diagnostic run after the
held-out evaluation, used for no tuning, restated 103 fixture sentences verbatim:

| Premise | Approved |
| --- | ---: |
| The sentence itself | 103/103 |
| The full passage containing it | 20/103 |

Against the full passage 50 of the 103 were labelled insufficient. With the year
changed, 0 of 35 sentences were approved. Treat a withheld result on a long
passage as weak evidence that support is absent.

## Acquired artifacts and terms

| File | Bytes |
| --- | ---: |
| `nli_stock/model.safetensors` | 283,353,172 |
| `nli_stock/tokenizer.json` | 8,656,624 |
| `nli_stock/spm.model` | 2,464,616 |
| `nli_stock/README.md`, `config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json` | 5,597 |
| `vitaminc/train.jsonl` | 193,958,244 |
| `vitaminc/dev.jsonl` | 32,876,983 |
| `vitaminc/test.jsonl` | 28,717,099 |
| `vitaminc/LICENSE`, `README.md`, `README.txt` | 3,354 |
| **Total download** | **550,035,689** |

- Model: [cross-encoder/nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall)
  at `a150876415327c80daeff35ca6f68f5ed8cf5c24`. The card states Apache-2.0; the
  [base model](https://huggingface.co/microsoft/deberta-v3-xsmall) is MIT.
- Data: [tals/vitaminc](https://huggingface.co/datasets/tals/vitaminc) at
  `be6febb761b0b2807687e61e0b5282e459df2fa0`. The
  [data license](https://github.com/TalSchuster/VitaminC/blob/main/DATA_LICENSE)
  is Wikipedia page terms or CC BY-SA 3.0.
- [SNLI](https://nlp.stanford.edu/projects/snli/) is CC BY-SA 4.0.
- [MultiNLI](https://arxiv.org/html/1704.05426) is mostly under OANC terms; its
  fiction section is CC BY-SA 3.0, CC BY 3.0 or US public domain.
- [FEVER annotations](https://fever.ai/download/fever/license.html) use Wikipedia
  page terms or CC BY-SA 3.0. A
  [Hugging Face mirror card](https://huggingface.co/datasets/fever/fever) also
  tags GPL-3.0, which that license text does not mention.
- Not settled by any of these publishers: whether trained weights count as a
  derivative of share-alike data. Keep data and weights local and unpublished.

The real tokenizer loads with the locked transformers 5.27.1 without
sentencepiece. Data, weights and reports stay under `data/verification/`
(about 0.8 GB after one run).

## Commands

```
make verifier-smoke                      # offline, fake model, no downloads
make ranking-setup                       # optional torch and transformers
make verifier-fetch ARTIFACT=nli_stock   # approved artifacts only
make verifier-fetch ARTIFACT=vitaminc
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
- Support inside a long passage is often missed. See [Results](#results).
- Claims must be atomic and segmented by the reader.
- VitaminC is Wikipedia revision text in English and may not transfer.
- The endpoint is local only, with no authentication or rate limiting.
