# Contributing

## Local setup

Use Git and Python 3.11 or later from the repository root. This is a documentation and repository-hygiene bootstrap, so there are no application dependencies to install or application tests to run. Read `README.md` and `AGENTS.md` before proposing work.

Keep secrets, private planning, datasets, indexes, model checkpoints and training outputs out of Git. The root `.clearcraft/` workspace is private and ignored. Do not force-add ignored files or copy private contents into public documentation, issues, logs or reviews. Preserve existing hooks and never bypass safeguards.

## Change process

Only the owner-authorized initial bootstrap may be committed directly to `main`. Subsequent work requires approved scope and a reviewed branch, using `feature/phase-NN-slug` or `fix/phase-NN-slug` with the approved phase number. Do not begin implementation or the next phase without authorization.

Use Conventional Commits, for example `docs: clarify bootstrap prerequisites`. Before committing:

```sh
git status --short
git diff --check
git diff --cached --check
git diff --cached --name-status
git diff --cached
```

Inspect complete staged contents, not just filenames. Verify effective exclusions with `git check-ignore --no-index -v .clearcraft/privacy-check .env .venv/privacy-check datasets/privacy-check indexes/privacy-check checkpoints/privacy-check training_outputs/privacy-check`. Ensure none of these private or generated paths is tracked.

CI in `.github/workflows/ci.yml` verifies required documentation, unfinished starter markers, tracked private/generated paths, effective ignore rules and whitespace. Report actual command outcomes and hosted CI status separately. No application test results should be claimed at this stage. Add stack-native checks and real regression coverage when application implementation is separately approved.

Update affected documentation alongside changes. Use the repository PR template and resolve review findings before merge. Describe only public scope and evidence. Do not push, create a PR, merge, deploy or change repository settings without authorization.
