## Phase and scope

State the approved public objective and requirements addressed. Identify the target branch and confirm that implementation or phase progression is authorized.

## Changes

Describe delivered behavior, architecture and dependency impact. Distinguish planned functionality from implemented behavior; for bootstrap changes, explicitly state that no application functionality is added.

## Verification

List exact local commands and observed results, including whitespace checks, staged-content review and privacy exclusions. Report hosted CI status separately. Explain unavailable or skipped checks; do not claim application tests for bootstrap-only work.

## Documentation

List README and contributor guidance updates, or explain why existing documentation remains accurate.

## Risks and rollback

Describe public limitations, privacy risks and recovery steps. Keep secrets, private plans, restricted data and local workspace contents out of this description and attached logs.

## Review checklist

- [ ] Verified approved scope, target branch and applicable checks
- [ ] Reviewed complete public diff for sensitive content and generated artifacts
- [ ] Verified effective ignore rules and preserved local safeguards
- [ ] Verified documentation against implemented behavior
- [ ] Reported actual verification outcomes and CI status without invented tests
- [ ] Stopped for owner review before merge or phase progression
