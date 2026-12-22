# Neural retrieval and trained reranker (Phase 04)

A local research harness that asks two questions: does semantic retrieval find
evidence BM25 misses, and does local fine-tuning order it better than the
unchanged pretrained cross-encoder. A negative result is a valid result. Nothing
here changes the API, viewer, contracts, default BM25 ranker, corpus pins or
judgments, and nothing is published or deployed.

## Layout

| Path | Contents |
| --- | --- |
| `services/api/app/neural_ranking/` | Dense cache, fusion, evaluation, pilot sampling, training, CLI |
| `benchmarks/ranking/settings.json` | Frozen settings and Wikipedia v1 pins (schema alongside) |
| `benchmarks/ranking/artifacts.json` | Immutable artifact revisions, digests, rights and approval flags |
| `data/ranking/` (ignored) | Model files, training source, pilot triples, checkpoints |
| `.retrieval/ranking/` (ignored) | Dense cache, run manifest, JSON reports and summaries |

## Dependencies

PyTorch, Transformers and safetensors are in the optional `ranking` group.
`make setup`, `make check` and the fake smoke run never need them. `make setup`
is an exact sync, so run `make ranking-setup` again after it. The two
`test_neural_ranking_torch.py` paths use tiny randomly initialized models and are
skipped, including in CI, when the group is absent.

## Approvals

A fetch or load is refused unless the artifact's `approved` flag is true in
`artifacts.json`. Changing it records an explicit owner decision. MS MARCO is
limited by [Microsoft's terms](https://microsoft.github.io/msmarco/Notice.html)
to non-commercial research. Do not infer any right to publish a demo, distribute
tuned weights or use them commercially. The stock cross-encoder declares
Apache-2.0 weights and was itself trained on MS MARCO.

## Method

- Passages are the 2,180 canonical Wikipedia v1 passages. Loading verifies the
  committed index, manifest, question, judgment and family digests.
- Dense: mean pooling over the attention mask, L2 normalization, exact cosine.
  The cache is bound to manifest, model and tokenizer revision, pooling, maximum
  length, dtype and ordered IDs.
- Fusion: up to 100 BM25 positive hits and 100 dense results, reciprocal rank
  with constant 60 and one-based ranks, ties by ascending passage ID.
- The top 50 fused candidates are frozen and digested before reranking. The
  fused, stock and tuned arms order exactly that set; ties keep fused rank.
- Pair tokenization is shared by both models: 256 tokens, truncating the passage
  first so query tokens are kept.
- Pilot: 10,000 training and 500 validation triples, one per normalized query,
  chosen by seeded hash (seed 42). Evaluation questions and corpus passages are
  excluded by exact normalized match. Paraphrases are not detected, what the
  pretrained models saw is unknown, and supplied negatives are not proven
  contradictions.
- Training: one epoch, AdamW 2e-5, 16 triples per optimizer step, float32, loss
  mean `softplus(negative - positive)`. `--microbatch` reduces memory through
  accumulation. No Wikipedia text is used for training or checkpoint selection.
- Unjudged passages count as grade zero; judged coverage is reported beside the
  metrics. Controls are listed separately and are not an abstention policy. The
  ten held-out answerable questions are exploratory.

## Commands

All commands run from the repository root.

```
make setup && make check && make retrieval-demo && make ranking-smoke
make ranking-setup                                 # optional dependencies
python3 scripts/acquire_wikipedia.py               # verify the restored corpus

# Only after the matching approval flag is set
make ranking-fetch ARTIFACT=dense_encoder          # reuses the local HF cache
make ranking-fetch ARTIFACT=cross_encoder
make ranking-fetch ARTIFACT=training_triples       # rerun to resume

make ranking-index DEVICE=mps
make ranking-prepare
make ranking-train DEVICE=mps                      # RANKING_ARGS="--microbatch 8"
make ranking-reload                                # fresh process
make ranking-eval DEVICE=mps                       # development only

# Freeze, then exactly one held-out comparison
make ranking-freeze DEVICE=mps
make ranking-eval DEVICE=mps HELD_OUT=1 MANIFEST=../../.retrieval/ranking/run-manifest.json
```

The held-out run is refused if settings, code, benchmark, dense cache or either
checkpoint differ from the run manifest, or if a held-out run was already
claimed (`.retrieval/ranking/held-out.used`). The claim is written before
scoring, so a failed run is reported, not repeated.

Reports are `.retrieval/ranking/report-*.json` (local, IDs and scores) and
`summary-*.md` (aggregates only, safe to share).

## Status and results

Run on 2026-12-22 on an Apple M3 Max (MPS, torch 2.16.0, transformers 5.27.1)
with all three artifacts approved by the owner. Ten answerable questions per
split, so every number is exploratory, not evidence of generalization.

| nDCG@10 / recall@10 | Development | Held-out (one run) |
| --- | --- | --- |
| BM25 (baseline) | 0.6648 / 0.75 | 0.5859 / 0.75 |
| Dense | 0.6232 / 0.90 | 0.6054 / 0.80 |
| Fused (hybrid) | 0.6777 / 0.85 | 0.6573 / 0.80 |
| Fused + stock reranker | 0.7886 / 0.90 | 0.7445 / 0.80 |
| Fused + tuned reranker | 0.7955 / 0.90 | 0.7511 / 0.80 |

| Paired nDCG@10 delta (wins/ties/losses) | Development | Held-out |
| --- | --- | --- |
| stock minus fused | +0.1109 (4/4/2) | +0.0872 (2/7/1) |
| tuned minus stock | +0.0069 (1/9/0) | +0.0066 (1/9/0) |
| tuned minus fused | +0.1178 (4/4/2) | +0.0938 (2/8/0) |

Recall@50 was 1.0 for dense and fused in both splits (BM25: 0.95 and 0.80).

### Training

10,000 triples from 39,780,811 source rows, 625 steps, 49.9 s, 200.6
triples/s, nonzero gradients, fresh-process reload difference 0.0.

| 500 validation triples | Before | After |
| --- | --- | --- |
| Pairwise loss | 0.0244 | 0.0274 |
| Pairwise accuracy | 0.988 | 0.988 |

Fine-tuning was unsuccessful: validation loss got worse, accuracy did not move,
and each split changed on only one question. The stock model already scored
98.8% on this validation sample, which leaves little to learn from it (it was
itself trained on MS MARCO). Dense retrieval alone was also below BM25 on
development nDCG@10. No setting was changed after seeing either result.

### Cost

| Warm, development | p50 ms | p95 ms |
| --- | --- | --- |
| BM25 search | 1.31 | 1.54 |
| Hybrid total | 5.00 | 5.71 |
| Hybrid + stock | 64.71 | 67.46 |
| Hybrid + tuned | 64.65 | 67.60 |

Index build 2.6 s with 4.0 s cold load for 2,180 passages (4 truncated).
Checkpoints: stock 91.8 MB, tuned 91.6 MB. At 256 tokens, 35 development
rerank pairs were truncated. MPS driver allocation sampled after training was
4.4 GB and process maximum RSS 1.4 GB; neither is a device peak.

### Error analysis

Read after scoring from the worst queries. Judgments and scores are unchanged.

- Unlabelled passage that plausibly answers, scored as wrong: `dev-mars-moons`,
  `dev-parrotfish-diet`, `dev-mallard-record`, `held-spermwhale-diet`. These
  understate quality for every arm. The reading is post hoc and by the
  implementer, so it needs independent review.
- Wrong attribute: `held-jwst-mirror`, where the tuned arm's top passage gives
  the secondary mirror's diameter, not the primary mirror's.
- Right topic without the fact: `held-snowdon-gauge`, where the introduction
  says "narrow gauge" and the 800 mm passage ranks below the top ten.
- No query was missing all positives from the 50 candidates.

### Recommendation

Keep BM25 as the only production ranker in this phase. Hybrid retrieval with the
stock reranker is the candidate worth a separately approved adoption decision,
at about 65 ms against 1.3 ms per query and two extra models. Do not adopt the
tuned checkpoint: it shows no meaningful gain and carries the MS MARCO
non-commercial restriction. A larger labelled benchmark should come first.

## Rollback

Withhold the merge or revert the commit. BM25 stays the only production path and
local data under `data/` and `.retrieval/` is left in place.
