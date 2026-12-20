# AGENTS.md

Conventions for working in this repository. `apps/web/AGENTS.md` carries additional
Next.js tooling rules that apply inside that directory.

## Commands

- `make setup` — install locked dependencies for both runtimes (network required once).
- `make check` — run every offline quality gate; all must exit zero.
- Never weaken a check to make it pass; fix the code or the fixture instead.

## Branches

- `feature/phase-NN-short-description` for phase work (for example
  `feature/phase-01-foundation`).
- `fix/`, `refactor/`, `docs/`, `chore/` with kebab-case suffixes for other work.
- Never push directly to `main`, force push, rewrite history or delete branches.

## Commits and pull requests

- Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`, ...).
- PR titles: `Phase NN: Description`, `Fix: Description` or `Refactor: Description`.
- Fill the PR template in `.github/pull_request_template.md` in its given order
  and preserve its headings.

## Language conventions

- Python: snake_case modules and functions, `test_*.py` tests, strict mypy.
- TypeScript: PascalCase classes and components, camelCase functions, `*.test.ts`
  tests, kebab-case directories, uppercase config keys.
- API routes are versioned and lowercase (`/v1/validate`).

## Contract notes

- The validation contract lives in `contracts/v1/bundle.schema.json` plus the
  semantic validators in both runtimes; the two implementations must reject the
  same documents with the same error codes and JSON Pointer paths. The check
  order is: parse, version, nonfinite scores, schema, duplicate IDs, passage ID
  formula, source metadata, offsets, slice, references, verdict pairs, status.
- "Source metadata" per snapshot/source pair means `source_url` and
  `source_text`; retrieval scores and versions may differ per passage. Source
  identity is the exact `(snapshot_id, source_id)` pair — key it with tuples
  (Python) or nested maps (TypeScript), never joined strings, because IDs may
  contain U+0000.
- Offset tokens may use any integral JSON number form (`27`, `27.0`, `2.7e1`);
  the schema guarantees integrality, both runtimes cast to integers for ID
  formatting, bounds and slicing, and passage IDs always use the canonical
  integer spelling. Fractions are schema errors.
- Passages that no claim cites are allowed; claims and verdicts must always
  resolve.
- Offsets are zero-based half-open Unicode code point ranges with no
  normalization. The TypeScript side must slice via code point arrays, never
  UTF-16 indices.
- Keep shared fixtures small. Fixtures use `example.invalid` sources and contain
  no personal data. Do not commit datasets, checkpoints, logs or private plans.
