# Vigilante

Vigilante is a planned citation-verifying AI answer engine. The intended stack is Python, FastAPI and Next.js, with hybrid retrieval, a trained reranker and a trained claim verifier.

**Status: repository bootstrap only.** This repository currently contains contribution guidance, privacy exclusions and repository-hygiene CI. No application, retrieval pipeline, trained models, API or user interface has been implemented.

## Getting started

Clone `https://github.com/DHIWAHAR-K/Vigilante.git` and work from the checkout root. Git and Python 3.11 or later are sufficient for the initial repository checks. No application dependencies, credentials or services are required at this stage.

Do not commit secrets, local environments, private planning documents, datasets, generated indexes, model checkpoints or training outputs. Keep local configuration in ignored environment files; any future `.env.example` must contain only non-secret example values.

## Usage

There is no runnable application yet. Inspect repository state with:

```sh
git status --short
git ls-files
```

A clean checkout produces no short-status entries. Tracked files are repository documentation, ignore rules and the CI workflow, not application artifacts.

## Development

- `README.md`: implemented status and entry point.
- `AGENTS.md`: scope and engineering guidance for coding agents.
- `CONTRIBUTING.md`: contribution and verification process.
- `.github/pull_request_template.md`: public review requirements.
- `.github/workflows/ci.yml`: documentation, whitespace and privacy-exclusion checks.

Run `git diff --check` for local whitespace verification and inspect `git diff --cached` before each commit. The workflow contains the full Python standard-library hygiene check and runs on pushes and pull requests. Its checks do not require application dependencies. Hosted CI results must be verified separately from local checks.

## Limitations

The architecture and stack above express project intent, not delivered functionality. There are no application tests, training results, evaluation metrics, deployment instructions or production-readiness claims. Implementation and research require separately approved scope. Ignore rules and local hooks are safeguards, not secret scanners or guarantees against copied confidential content.
