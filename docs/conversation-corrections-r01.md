# Phase 06 corrections addendum (r01)

This addendum labels the historical Phase 06 results accurately after the
corrections in `vigilante-phase-06-corrections-r01.md` (2026-12-23). No frozen
evaluation was repeated, no threshold was retuned and no adoption requirement
was lowered. The governing brief remains
`vigilante-phase-06-conversational-engine.md` r1.

## Finding 1: the baseline comparisons were invalid

The 2026-12-22 calibration and test runs evaluated the full-passage and
single-sentence baselines with `threshold=None`, which disables the support
gate. Neither baseline found a feasible calibration threshold in that run, so
their zero-approval counts described a disabled policy, not measured
discrimination.

- **Withdrawn claim:** "supported recall improved from 0.0 (full passage) to
  0.875 (windows)". The full-passage 0.0 was an artifact of the disabled
  comparator. The recall improvement over full passage is **unproven**, not a
  pass and not a failure.
- The gate outcome is unchanged and remains honest: the window policy failed
  the frozen test on its own measured counts (support precision 35/41 =
  85.4% against ≥95%, false approvals 6/80 = 7.5% against ≤5%, and one of
  twelve mandatory wrong-date/negation controls approved against zero), so
  `adopted` stays false and automatic verification stays disabled.
- Corrected behaviour: baselines are excluded from deployable selection, each
  arm is scored at its own calibration-frozen threshold, an infeasible
  baseline is reported as `comparator_unavailable` (never as zero approvals),
  and adoption is refused with `full_passage_baseline_unavailable` when the
  required baseline evidence is missing.

## Finding 2: the end-to-end accounting was misleading

The saved end-to-end report counted answered/answerable as "answer
correctness", counted unexpected abstentions and clarifications as "false
approvals", and accumulated reference-fact denominators only for answered
turns, so omissions shrank the recall denominator. Source membership was used
as if it were support.

- **Relabelled:** the "37 false_approvals" in the saved report were almost
  entirely unexpected abstentions by the disabled gate on answerable turns,
  plus one transport failure — none were approved claims. With zero approved
  answers there were no false approvals to count, and no precision estimate
  exists: `N/A (human review pending)`.
- The `e2e-switch-03` generation error remains visible in its intended class
  denominator (`topic_switch`) as a transport failure.
- Corrected behaviour: denominators are defined from the frozen suite before
  any output is processed (answerable reference facts count even when a turn
  abstains or fails); transport failures, clarifications, abstentions,
  answered turns and outage behaviour are separate dispositions; coverage is
  reported separately from human-judged correctness; no substring or
  document-ID match is treated as proof of support.

## Finding 3: serving evidence is now mandatory

The adoption loader previously checked the test-report hash only when both
the hash and the report happened to exist, and accepted a missing threshold.
The corrected loader refuses to serve unless the adoption record, the frozen
run manifest, both single-use locks, the passing test report, the exact
finite threshold, the matching selection settings, the gate counts, the
mandatory-control outcome and the verifier identity and temperature all
agree. The runtime resolves the single Phase 05 approved verifier once and
reuses that instance, with no 1.0 temperature fallback. Default-off
behaviour and the Phase 05 protections are unchanged.

## Local evidence loss (2026-12-23)

The `Vigilante-phase-06` worktree directory, including the git-ignored
`data/conversation/` tree, was found deleted on 2026-12-23 after the review.
Lost with it: the saved end-to-end traces (40 scored-turn and 21
setup-history drafts), the evaluation and calibration reports, the run
manifest, both single-use locks, the local Qwen2.5-1.5B-Instruct copy and
the browser screenshots (the screenshots were regenerated from a fresh
export; see the implementation report). Intact: every tracked file (the
frozen suites, the 50-turn identities, all code), the branch and PR #7 at
`56481cd`, the Phase 05 checkpoint and adoption in the original checkout,
and the recorded input hashes in the Library implementation report.

The single-use locks were **not** recreated: fabricating them would falsify
the single-run record. Any future evaluation re-run requires explicit owner
authorization, which the governing brief already demands.

Consequence for review: the human review packet
(`data/conversation/reports/human-review-packet-v1.json`, built by
`python -m app.conversation.cli review-packet`) maps all 50 frozen turn IDs
to `blocked_missing_evidence` because the drafts and terminal decisions
cannot be reconstructed. The missing inputs are requested, not regenerated:
re-running the real end-to-end suite is prohibited for this corrections
round. The saved output cannot measure an enabled-policy effect.
