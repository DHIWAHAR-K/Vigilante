# Fixture inspector

A desktop-first, read-only inspector for synthetic, preassigned citation labels. There is no retrieval, generation, live verification, or external runtime API. All fixture text is rendered as plain text. Assets and fonts are local/system-provided.

## Run

Use Node 24 and npm. From `web/`:

```sh
npm ci
npm run dev
```

Open http://127.0.0.1:3000/. Run the repository's Python fixture service separately on `127.0.0.1:8000`. The browser uses only `/api/fixtures/{id}` on the same origin. The server permits exactly `supported`, `contradicted`, `unchecked`, and `no-evidence`, uses a fixed loopback upstream, rejects redirects, and returns a generic unavailable response on failure. There is no configurable upstream host. Stop the development process with Ctrl-C.

The inspector distinguishes supported, contradicted, unchecked, and no-evidence fixtures. Select citations with native keyboard-focusable buttons; citation order matches the envelope, not passage storage order. Evidence highlighting uses half-open Unicode code-point offsets into the exact source text. It never normalizes or trims source text. Selection clears prior results immediately; failed validation or requests leave no stale positive label.

## Quality gates

```sh
npm test
npm run test:contracts
npm run test:web
npm run check
npm run build
```

Tests run locally without a service or external requests. `check` runs ESLint, strict TypeScript, and Prettier. Next.js telemetry is disabled in development and build scripts. Installation uses `package-lock.json`; dependencies are not fetched by tests or the production build.

`src/lib/contract.ts` exports `validateAnswer(value: unknown): Answer`, which throws a generic error on failure, and `sliceCodePoints`. The validator imports the repository's shared JSON Schema directly and independently checks reference identity, unique IDs, exact citation/verdict pairing, ranges, label rules, finite scores, and Unicode scalar validity. It neither coerces input nor fills defaults.

For JSON stdin/stdout interoperation from the repository root:

```sh
web/node_modules/.bin/tsx web/scripts/roundtrip.ts < tests/fixtures/valid/supported.json
```

The executable helper emits only a validated envelope on stdout. Invalid input exits nonzero with a generic stderr message. Parsed values and array order are preserved; insignificant JSON formatting is not. Shared schema and fixtures must remain alongside `web/`; this directory is not a standalone contract distribution.
