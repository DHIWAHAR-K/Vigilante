# Phase 06 corrections r04

Corrections brief `vigilante-phase-06-corrections-r04.md` (2026-12-25),
applied on top of the r03 head `1dfcf1a` as commit `2b1e1ba`.

## Finding 1 — an unavailable baseline could still qualify

The adoption loader compared the frozen comparator settings between
the calibration report and the run manifest for equality, but never
checked eligibility: when both records agreed the full-passage
baseline was unavailable (or the comparator mapping was missing from
both), equality held and the record could still qualify for adoption
even though the producer never measured that baseline.

The comparator mapping is now validated like the rest of the serving
evidence. Both baseline arms must be present; a measured arm carries
`available` exactly `true` with a finite float threshold from the
frozen calibration grid, recomputed from the frozen settings with the
producer formula; an unmeasured arm carries no threshold; and the
full-passage baseline must be measured, or the record refuses to
load. The single-sentence arm may stay unavailable. The equality and
derived-gain checks from earlier corrections are retained.

## Finding 2 — malformed counts escaped the controlled refusal

The loader called `.get` on the counts value before checking its
type, so a truthy non-mapping value (for example a JSON array) raised
`AttributeError`, which the runtime handler — built to catch
`ConversationError` — let escape as an uncontrolled crash instead of
the controlled unavailability.

The counts container is now validated as a mapping before either arm
is accessed, and a wrong shape raises `ConversationError` like every
other evidence mismatch. No broad exception catch was added; the
runtime stays unavailable and the API keeps its 503 response for
conversation turns.

## Checks

`make check` passes (354 Python tests, 2 skipped; mypy strict; web
lint, typecheck, tests and build; exchange; smokes) and
`make retrieval-demo` passes from `2b1e1ba`. Research status is
unchanged and unresolved: the frozen test run failed the gate,
automatic verification stays disabled and no conversation adoption
record exists.
