# Repository guidance

## Scope and architecture

Vigilante is at repository-bootstrap stage. Its planned citation-verifying answer engine uses Python, FastAPI, Next.js, hybrid retrieval, a trained reranker and a trained claim verifier. None of those application components exists yet. Do not introduce application code, dependencies, training jobs, external services or speculative module layouts as part of bootstrap maintenance.

Keep public documentation accurate about delivered behavior. Private planning belongs only in the ignored root `.clearcraft/` workspace; never copy its contents into public files, commit messages, logs or review descriptions. Treat secrets and restricted data as sensitive, and indexes, datasets, checkpoints and training outputs as non-source artifacts.

## Development

Initial checks require Git and Python 3.11 or later, with no application dependency installation. Run `git diff --check` and review the full staged diff. CI in `.github/workflows/ci.yml` checks required documentation, unresolved starter markers, private paths, generated artifacts and effective ignore rules using the Python standard library.

For later approved implementation, use focused modules, explicit interfaces and reproducible dependencies. Establish stack-native formatting and static checks alongside the first application components. Add real regression tests for behavior changes; do not invent passing application tests for an empty repository. Never weaken privacy checks to obtain a pass.

## Delivery

Work only on the approved branch and scope. Initial bootstrap alone is authorized directly on `main`; subsequent changes require an approved branch and review. Inspect staged names and complete contents, exclude private material, use Conventional Commits and update affected documentation in the same PR. Follow the repository PR template and stop for review before merge. Never overwrite existing hooks, bypass safeguards, push, deploy or begin implementation without authorization.
