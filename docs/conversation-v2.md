# Phase 06B Stage A: the v2 evaluation pipeline

Stage A of Phase 06B (`vigilante-phase-06b-answer-quality.md`, r1,
2026-12-26) delivers experiment readiness, not demonstrated model
quality. Everything here is offline: no model or dataset acquisition, no
real inference, no held-out scoring, no activation. The v1 suites,
locks, traces and reports are preserved read-only and are never reused
for a fresh test.

## Layout

- `services/api/app/conversation/v2/runroot.py` — the explicit private
  run root, single-use run IDs, atomic stage reservations, the immutable
  manifest, durable per-turn records, private raw data separated from
  redacted summaries.
- `services/api/app/conversation/v2/backup.py` — hash inventory, mirror
  without overwriting, restore into empty scratch, byte-exact
  comparison, receipts that block progression.
- `services/api/app/conversation/v2/authoring.py` — v2 authoring
  template, structural and label validation, the exclusion inventory and
  disjointness checks, human sign-off digests, synthetic smoke fixtures.
- `services/api/app/conversation/v2/candidate.py` — the offline
  candidate selection over the existing bounded sentence windows and its
  offline comparison with the unchanged Phase 06 policy.
- `services/api/app/conversation/v2/pipeline.py` — the guarded stages
  and the synthetic rehearsal.
- `services/api/app/conversation/v2/cli.py` — the documented commands.

## Usage

All commands run offline from the repository root:

    make conversation-v2-smoke          # synthetic rehearsal, safe in CI
    make conversation-v2-preflight       # readiness checks
    make conversation-v2-freeze RUN_ID=... CASES=... SIGNOFF=...
    make conversation-v2-calibrate RUN_ID=...
    make conversation-v2-evaluate RUN_ID=...
    make conversation-v2-export-traces RUN_ID=...
    make conversation-v2-import-labels RUN_ID=... LABELS=...

or directly:

    cd services/api && uv run --no-sync python -m app.conversation.v2.cli <command>

### The private run root

Runs live outside every worktree under an owner-configured root
(default `~/Vigilante-research-artifacts`, override with
`VIGILANTE_RESEARCH_ROOT`), one directory per single-use run ID. There
is no default write to a shared run. A reused, partially reserved or
tampered run refuses; a crash leaves a consumed or blocked run, never an
automatic replay. The manifest records the labels digest, split, input
hashes, code revision, generator and verifier revisions, temperature,
settings, prompts, seed, environment and dependencies, and every stage
record binds to the manifest digest it ran under.

### Backup verification

Real stages require an owner-approved independent backup destination
(`--backup-destination` or `VIGILANTE_V2_BACKUP_DEST`) outside the run
root. Each stage inventories the run, mirrors it without overwriting,
restores into empty scratch storage, compares every byte by digest and
verifies counts; the receipt blocks progression when missing, unverified
or when the mirror changed. Nothing ever uploads automatically — there
is no network code. Demonstrating this on disposable synthetic
directories (the rehearsal and tests) is not proof of an independent
backup; that requires an owner-approved destination on separate
storage.

### Stage authorization

Real actions require an explicit stage selection on the command line,
approved inputs, completed earlier stages, a valid backup receipt and a
stage-specific authorization variable:

    VIGILANTE_V2_AUTHORIZE_FREEZE=1
    VIGILANTE_V2_AUTHORIZE_CALIBRATION=1
    VIGILANTE_V2_AUTHORIZE_EVALUATION=1
    VIGILANTE_V2_AUTHORIZE_TRACE_EXPORT=1
    VIGILANTE_V2_AUTHORIZE_LABEL_IMPORT=1

Real model inference is not authorized in Stage A: calibration and
evaluation refuse any run whose manifest is not synthetic. A real freeze
requires 40 cases per label and a research manifest with the code
revision, settings digest and dependency digest; gold labels are never
model-generated and require a human sign-off whose digests match the
authored cases (reference facts, evidence, labels, mandatory controls,
expected dispositions).

### Authoring

`AUTHORING_TEMPLATE` in `authoring.py` shows the required fields. New
cases must be disjoint from the prior v1 splits, article families,
questions and the Phase 05 diagnostics; the exclusion inventory fails
closed when any source is missing. Only synthetic smoke fixtures are
authored in Stage A; original or rights-cleared material and reviewer
staffing are proposed for owner review before any real freeze.

### The candidate selection

The candidate reuses the existing bounded sentence windows unchanged
and only changes prioritization: windows containing claim entities and
numeric or date qualifiers first, conflict-carrying windows reserved so
the unchanged contradiction veto can see them (precision is never
relaxed for coverage), adjacent context retained, then lexical fill.
Selection is deterministic, caps stay fixed, the NLI direction and
aggregation policy are reused from Phase 06, and missing scores stay
unavailable. `compare_with_phase06` reports both selections on
identical inputs for offline comparison; live serving is untouched.

## Stop conditions

Stop and seek owner approval before: downloading any model or dataset,
running real inference or a held-out evaluation, reusing v1 material or
thresholds, enabling automatic verification, or beginning Stage B.
Failure is a valid result; never tune on test, rerun a failure or
enable automatically.

## Rollback

Roll back by withholding merge or reverting the scoped commits; never
by deleting evidence. Run directories, mirrors and receipts are
append-only records of what happened.
