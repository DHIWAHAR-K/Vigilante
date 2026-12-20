import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";

import { fixturesRoot } from "../src/lib/schema.ts";
import { validateDocument } from "../src/lib/validate.ts";
import type { Bundle } from "../src/lib/types.ts";

const validPath = join(fixturesRoot, "valid", "observatory.json");
const invalidDir = join(fixturesRoot, "invalid");
const manifest: Record<string, string> = JSON.parse(
  readFileSync(join(invalidDir, "manifest.json"), "utf8"),
);

test("valid fixture passes", () => {
  const result = validateDocument(readFileSync(validPath, "utf8"));
  assert.deepEqual(result, { valid: true });
});

test("every valid fixture passes", () => {
  const validDir = join(fixturesRoot, "valid");
  for (const file of readdirSync(validDir)) {
    if (file.endsWith(".json")) {
      const result = validateDocument(readFileSync(join(validDir, file), "utf8"));
      assert.deepEqual(result, { valid: true }, file);
    }
  }
});

test("integral float offset tokens format canonically in IDs", () => {
  for (const name of ["observatory-float-offset.json", "observatory-exponent-offset.json"]) {
    const result = validateDocument(readFileSync(join(fixturesRoot, "valid", name), "utf8"));
    assert.deepEqual(result, { valid: true }, name);
  }
});

test("noncanonical passage IDs are rejected as passage-ID errors", () => {
  const result = validateDocument(
    readFileSync(join(invalidDir, "passage-id-noncanonical.json"), "utf8"),
  );
  assert.deepEqual(result, {
    valid: false,
    code: "E_PASSAGE_ID",
    path: "/passages/0/id",
  });
});

test("distinct NUL source identities do not collapse", () => {
  const result = validateDocument(
    readFileSync(join(fixturesRoot, "valid", "nul-source-identities.json"), "utf8"),
  );
  assert.deepEqual(result, { valid: true });
});

test("true NUL source conflicts are still rejected", () => {
  const result = validateDocument(
    readFileSync(join(invalidDir, "nul-source-conflict.json"), "utf8"),
  );
  assert.deepEqual(result, {
    valid: false,
    code: "E_SOURCE_MISMATCH",
    path: "/passages/1/source_text",
  });
});

test("duplicate verdicts on NUL-identified pairs are still rejected", () => {
  const result = validateDocument(
    readFileSync(join(invalidDir, "nul-duplicate-verdict.json"), "utf8"),
  );
  assert.deepEqual(result, {
    valid: false,
    code: "E_DUPLICATE_VERDICT",
    path: "/verdicts/1",
  });
});

test("every invalid fixture is rejected with its expected code", () => {
  for (const [name, expectedCode] of Object.entries(manifest)) {
    const result = validateDocument(readFileSync(join(invalidDir, name), "utf8"));
    assert.equal(result.valid, false, name);
    assert.equal(result.code, expectedCode, name);
    assert.ok(result.path.startsWith("/"), name);
  }
});

test("missing passage reports the unresolved reference code and path", () => {
  const result = validateDocument(readFileSync(join(invalidDir, "missing-passage.json"), "utf8"));
  assert.deepEqual(result, {
    valid: false,
    code: "E_UNRESOLVED_REF",
    path: "/claims/2/passage_ids/0",
  });
});

test("non-BMP offsets are code points, not UTF-16 code units", () => {
  const bundle: Bundle = JSON.parse(readFileSync(validPath, "utf8"));
  const passage = bundle.passages[2];
  if (passage === undefined) {
    throw new Error("fixture passage missing");
  }
  assert.equal(Array.from(passage.source_text)[0], "\u{1f320}");
  // one supplementary character: 90 UTF-16 code units vs 89 code points
  assert.equal(passage.source_text.length, Array.from(passage.source_text).length + 1);
  const naivePrefix = Array.from(passage.source_text.slice(0, passage.start)).length;
  assert.equal(naivePrefix, passage.start - 1); // a UTF-16 slice lands one code point short
  const naiveCodeUnitStart = passage.source_text.indexOf(passage.text);
  assert.equal(naiveCodeUnitStart, passage.start + 1); // UTF-16 indexOf would miss the span
});

test("wrong version is rejected before schema validation", () => {
  const result = validateDocument(readFileSync(join(invalidDir, "wrong-version.json"), "utf8"));
  assert.deepEqual(result, { valid: false, code: "E_VERSION", path: "/schema_version" });
});
