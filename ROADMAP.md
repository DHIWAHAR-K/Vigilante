# Vigilante build checklist

Start with 01. The first working answer is 03, the first clickable demo is 04, and the first verified demo is 07. Keep live web search off until the fixed-corpus results are reproducible.

## How to delegate

Give one agent a phase and its prerequisites. After 01, the verifier can run alongside retrieval. After 02, ranking can run alongside the API and UI work. Keep heavy training runs sequential on the Mac. The integration agent owns shared wiring.

> Implement only phase NN. Read its prerequisites and inspect the existing code first. Reuse the shared contracts. If a contract must change, stop and propose the change. Return changed files, exact commands, test results, artifacts and blockers. Do not start the next phase or publish anything. Leave any unproven item unchecked.

Tick tasks when their evidence is available. The reviewer checks the final box in each phase after rerunning the acceptance test. A completed experiment is not proof of improvement.

## 01 · Lock the interfaces

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Platform · Start here · contracts/ and tests/fixtures/ · PR: [#1](https://github.com/DHIWAHAR-K/Vigilante/pull/1)

- [x] Create a Python service, a web app and a shared test command. Document setup for the M3 Max and a CPU-only test path.
- [x] Define versioned records for questions, passages, claims and verdicts. Include stable source IDs, text offsets, scores and model versions.
- [x] Add a tiny offline fixture with one supported claim, one contradiction and one question with no evidence.
- [x] **Acceptance:** Pass a round-trip contract test and reject a citation pointing to a missing passage.

## 02 · Build a searchable corpus

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Retrieval · Needs 01 · ingestion/ and retrieval/

- [ ] Pin a small Wikipedia snapshot. Record its license, checksum, chunking rules and source URLs in a manifest.
- [ ] Chunk and deduplicate articles. Preserve article offsets so a citation can reopen the exact text.
- [ ] Build BM25 and dense indexes, then fuse their rankings. Expose one search command with a mode switch.
- [ ] Freeze labeled evaluation queries and relevance judgments against this snapshot. Keep training and tuning queries separate.
- [ ] **Acceptance:** Rebuild twice and compare top results on fixtures. Save BM25 and hybrid nDCG@10 and latency as the baseline.

## 03 · Answer one question end to end

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

API · Needs 02 · api/ and generation/

- [ ] Connect retrieval to a small local generator through an adapter. Keep a deterministic fake for tests.
- [ ] Return claims with numbered passage references from POST /ask. Reject invented IDs and mark unchecked claims as unverified.
- [ ] Stream complete claim events, then a final source list. Return an explicit insufficient-evidence response on empty retrieval.
- [ ] **Acceptance:** Run a terminal demo: answer a known question, open its exact source and abstain on the missing-evidence fixture. Save this unverified baseline.

## 04 · Make citations inspectable

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Frontend · Needs 03 · web/

- [ ] Build a no-login Next.js chat screen with streaming text, cancel, retry and an empty state.
- [ ] Open a source card from each citation. Highlight the exact passage and show its title and original URL.
- [ ] Render pending, supported, unsupported and unchecked states from fixture events. Never show a verified badge for an unchecked claim.
- [ ] **Acceptance:** Test two citations to the same article, a dropped stream and an unanswered query. Confirm each click opens the correct span on mobile and desktop.

## 05 · Train the reranker

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Ranking · Needs 02 · training/ranker/

- [ ] Check [MS MARCO](https://huggingface.co/datasets/microsoft/ms_marco) usage terms. Pin a manageable subset and build positive and hard-negative pairs without evaluation overlap.
- [ ] Score a fixed candidate pool with an off-the-shelf cross-encoder. Save its ranking, nDCG@10 and timing.
- [ ] Fine-tune a cross-encoder locally. Save seeds, configuration, checkpoint and peak memory. Tune only on development data.
- [ ] **Acceptance:** Compare all rankers on identical held-out queries and candidates. Deliver a reloadable model and a results table, even if it loses.

## 06 · Train the citation verifier

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Verification · Needs 01 · training/verifier/

- [ ] Prepare licensed claim-passage pairs labeled supported, contradicted or insufficient. Split by source document and hold out examples with swapped names, numbers and dates.
- [ ] Evaluate an untuned entailment baseline, then fine-tune a compact model. Save the label mapping and checkpoint.
- [ ] Choose a support threshold on development data. Return a verdict, confidence and evidence offsets for each claim-citation pair.
- [ ] **Acceptance:** Reload the model and run held-out tests. Report false approvals and missed support, with one concrete error example of each observed kind.

## 07 · Check claims before displaying them

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Integration · Needs 03 through 06 · api/ and workers/

- [ ] Wire the ranker and verifier into the answer path with independent switches for baseline runs.
- [ ] Split compound sentences into claims. Check each cited passage, remove unsupported references and retain only supported claims in verified mode.
- [ ] Allow one rewrite using retrieved evidence, then recheck. If nothing passes, abstain. On timeout show verification unavailable, never verified.
- [ ] Log request IDs, candidate ranks, verdicts, edits and timings. Stream only approved text in verified mode.
- [ ] **Acceptance:** Replay a deliberately wrong date, a mixed-support answer and a verifier outage through the UI. Confirm no unsupported text flashes as verified.

## 08 · Handle follow-up questions

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Conversation · Needs 07 · conversation/ and training/rewriter/

- [ ] Keep anonymous conversation context isolated by session. Start with a simple context-based rewrite baseline.
- [ ] Build a small set of multi-turn examples with standalone rewrites. Split by conversation and fine-tune a small LoRA rewriter locally.
- [ ] Compare retrieval with raw follow-ups, baseline rewrites and learned rewrites. Keep the simpler option if it wins.
- [ ] **Acceptance:** Test a pronoun follow-up, a topic switch and a fresh session. Verify each answer cites newly retrieved evidence without leaking previous sessions.

## 09 · Measure the finished system

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Evaluation · Needs 08 · eval/ and web/eval/

- [ ] Freeze 50 demo questions, including unanswerable and follow-up cases. Separately pin an [ALCE](https://github.com/princeton-nlp/ALCE) subset and document its matching evidence corpus and scoring method.
- [ ] Compare BM25, hybrid, off-the-shelf and trained reranking. Toggle verification on identical drafts to isolate its effect.
- [ ] Use an independent scorer or blinded human labels, not the trained verifier itself. Report citation precision, recall, correctness, answer coverage, abstentions and p50/p95 latency.
- [ ] Publish an internal results page with sample counts, model versions, trade-offs and linked failure traces. Label adapted benchmarks clearly.
- [ ] **Acceptance:** Reproduce the report with one command and account for all 50 traces, including failures. Record whether trained ranking beats BM25 and the stock ranker on nDCG@10 and whether verification improves citation precision without hiding coverage loss.

## 10 · Ship the public demo

- [ ] Reviewer reran acceptance; record PR and evidence here before merge.

Release · Needs 09 · deployment/ and documentation

- [ ] Prepare versioned index shards, snapshots and model artifacts for Cloudflare R2. Check redistribution rights before uploading anything.
- [ ] Test FastAPI and workers on Render against a small index. If live inference cannot fit, serve clearly labeled precomputed examples with real traces and keep live mode local.
- [ ] Connect the Vercel frontend. Add rate limits, request timeouts and version-aware caching that excludes private conversation context.
- [ ] Prepare Hugging Face model cards, permitted weights, evaluation scripts and results. Document local reproduction, limitations and any missed targets.
- [ ] **Acceptance:** After owner approval, publish the permitted artifacts and demo. Verify in a signed-out browser that a visitor can inspect an answer, its evidence and the evaluation report without a key.

## Optional after launch

- [ ] Add opt-in accounts, collections, saved answers and feedback in Neon Postgres. Verify that one account cannot read another account’s data.
- [ ] Persist opt-in chat history in Supabase. Test deletion and session isolation while preserving anonymous access.
- [ ] Add a live-search toggle with a spending cap and a fixed-corpus fallback. Keep live results out of the reproducible benchmark.
