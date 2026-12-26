# Phase 06 corrections r03

Corrections brief `vigilante-phase-06-corrections-r03.md` (2026-12-25),
applied on top of the r02 head `f98e505` as commit `c1d435d`.

## Finding 1 — derived recalls

The conversation adoption loader trusted the report's baseline approvals
count and two reported recall floats. A doctored baseline (approvals 40,
true approvals 40, false approvals 0, refreshed report digest, stale
reported recall) would pass static inspection and mask a regression.

The loader now validates both count records structurally (complete
integer-only containers, no booleans or negatives, no approvals-only
baselines, no impossible totals or zero denominators, per-arm population
equality with the frozen suite totals), derives both supported recalls
with the existing `supported_recall` helper, requires the reported values
to agree with the derived ones, and enforces strict gain of the window
recall over the derived full-passage baseline. Deployment minima apply to
the window arm only.

## Finding 2 — calibration contents and checkpoint identity

The loader checked input hashes and calibration report bytes but not its
contents, and matched the running verifier to the test report alone. The
frozen checkpoint identity is now recomputed with the existing
`frozen_inputs` algorithm against the approved local checkpoint resolved
through the Phase 05 verifier adoption record, never a report-supplied
path. The calibration report contents (chosen policy, comparator
settings, verifier identity including temperature) are bound to the run
manifest, and both label fingerprints are recomputed and compared. Any
mismatch fails closed with the controlled unavailable response.

## Checks

`make check` passes (352 Python tests, 2 skipped; mypy strict; web lint,
typecheck, tests and build; exchange; smokes) and `make retrieval-demo`
passes from `c1d435d`. Research status is unchanged and unresolved: the
frozen test run failed the gate, automatic verification stays disabled and
no conversation adoption record exists.
