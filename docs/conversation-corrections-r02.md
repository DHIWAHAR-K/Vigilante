# Phase 06 corrections addendum (r02)

Corrections under `vigilante-phase-06-corrections-r02.md` r1 (2026-12-23).
Scope: the two engineering findings below plus the documented recovery
workflow for the missing original evidence. No model was acquired, no
generation or scoring ran, no lock was reconstructed, no frozen evaluation
was repeated, and the blocked v1 human review packet is preserved unchanged.

## Finding 1: serving validation was incomplete

The adoption loader range-checked the outer threshold and served it without
comparing it with the nested frozen threshold, and accepted gate counts
containing only an `approvals` key without establishing precision, false
approvals or recall improvement.

Corrected behaviour (all recomputed independently at load time, fail-closed
with a safe unavailable response, never a fallback threshold or crash):

- One finite non-null threshold is reconciled across the adoption record,
  the nested policy record, the test report and the run manifest; an outer
  threshold that differs from the frozen nested value refuses to serve.
- Selection settings are validated against the configured bounds.
- Gate counts must be complete integers and internally consistent
  (`false_approvals == approvals − true_approvals`,
  `non_supported == inputs − gold_supported`); precision, false-approval
  rate and minimum approvals are recomputed against the frozen targets in
  `benchmarks/conversation/settings.json`.
- The full-passage baseline must be measured (not
  `comparator_unavailable`) and the supported recall must be strictly above
  it by the configured gain.
- The mandatory control set must be complete (the total must match the
  frozen test suite) with nothing approved.
- The policy is bound to the frozen inputs (settings, calibration suite,
  test suite hashes) and the calibration report hash recorded in the
  manifest.

## Finding 2: run creation could overwrite prior evidence

`freeze` wrote the manifest before checking the existing lock, so changed
calibration could invalidate prior evidence even when the freeze returned
an error, and the check-then-write scoring claim permitted overlapping
attempts.

Corrected behaviour: the existing manifest and both locks are checked
before anything is written; a fresh run namespace is reserved exclusively
(`O_CREAT | O_EXCL`) before artifacts are produced and finalized with the
manifest hash; the manifest is written atomically (temporary file plus
rename); the single-use scoring claim is an atomic exclusive create before
any scoring work. Completed and partially reserved runs are never
overwritten; repeated, overlapping and changed-calibration attempts all
refuse with existing evidence bytes unchanged (covered by regression tests
that run concurrently and in isolated temporary directories).

## Missing original evidence: status and recovery

Status unchanged from r01: the original traces, calibration/test reports,
run manifest and locks are absent (the worktree data tree was lost on
2026-12-23; cause not independently established; no local Time Machine
snapshot; external backups unknown). This addendum documents the finding
but is not a replacement for scored traces: the v1 human review packet
remains blocked (`blocked_missing_evidence` for all 50 turn IDs), the 37
historical unexpected abstentions were not false approvals, and disabled
output cannot establish an enabled-policy effect.

### Recovery workflow (if the owner supplies an authentic backup)

1. Inspect the supplied copy read-only; never write into a worktree from it.
2. Verify provenance: the recorded SHA-256 hashes from the Phase 06
   implementation report (calibration labels `8c428da5…`, calibration pairs
   `f1ce2896…`, test labels `e1c4204c…`, test pairs `01458456…`, settings
   `82f61371…`, Phase 05 checkpoint `1a28ea2c…`, calibration report
   `a7d2fc4e…`) and the suite hash `6c7df11a…` for the 50-turn identities.
3. Only then propose a restoration for separate owner review. Locks,
   labels and trace history are never fabricated or backfilled; a hash
   mismatch means the copy is not the missing evidence.

### Durable private artifact storage

Worktrees are disposable; research evidence must not live only inside one.
After every research run, mirror the git-ignored `data/conversation/` tree
(and `data/verification/` for Phase 05) to a durable private location
outside any worktree, for example
`~/Vigilante-research-artifacts/<run-id>/`, together with a copy of the
run manifest and its hashes. Keep that location out of Git, back it up
independently, and record where it lives. Private plans, traces, model
files and raw reports are never committed.

### Proposal for a new run (authorization required; not executed)

Re-establishing measured evidence would require a separately authorized
new run: a fresh run ID, fresh long-context calibration and test data
(disjoint from all prior material), a preflight backup of every artifact
to the durable location before scoring, the same freeze/eval single-use
discipline, and a human review plan with paired before/after correctness
and claim-support labels. No part of this proposal has been executed.

## Research completion

Research completion remains blocked pending valid evidence and human
grading. Automatic verification stays disabled; the serving endpoint stays
fail-closed (safe 503) without the complete evidence chain.
