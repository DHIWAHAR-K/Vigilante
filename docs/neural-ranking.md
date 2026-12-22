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

Real indexing, training and comparison have not been run: the artifacts await
owner approval. No research result or recommendation exists yet.

## Rollback

Withhold the merge or revert the commit. BM25 stays the only production path and
local data under `data/` and `.retrieval/` is left in place.
