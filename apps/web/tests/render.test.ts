import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";

import { fixturesRoot } from "../src/lib/schema.ts";
import { FIXTURE_DISCLAIMER, buildSections } from "../src/lib/render-tree.ts";
import type { Bundle } from "../src/lib/types.ts";

const bundle: Bundle = JSON.parse(
  readFileSync(join(fixturesRoot, "valid", "observatory.json"), "utf8"),
);
const sections = buildSections(bundle);

test("renders one section per question, in question order", () => {
  assert.equal(sections.length, bundle.questions.length);
  assert.deepEqual(
    sections.map((section) => section.questionId),
    bundle.questions.map((question) => question.id),
  );
});

test("answered questions carry claims with verdict annotations", () => {
  const opening = sections[0];
  if (opening === undefined) {
    throw new Error("fixture section missing");
  }
  assert.equal(opening.status, "answered");
  assert.equal(opening.claims.length, 2);
  const supported = opening.claims.find((claim) => claim.id === "claim-opening-1998");
  const contradicted = opening.claims.find((claim) => claim.id === "claim-opening-1989");
  assert.ok(supported && contradicted);
  assert.equal(supported.verdicts[0]?.label, "supported");
  assert.equal(contradicted.verdicts[0]?.label, "contradicted");
});

test("abstained questions render with no claims", () => {
  const architect = sections[1];
  if (architect === undefined) {
    throw new Error("fixture section missing");
  }
  assert.equal(architect.questionId, "q-architect");
  assert.equal(architect.status, "abstained");
  assert.deepEqual(architect.claims, []);
});

test("cited excerpts highlight the exact span with code point offsets", () => {
  const tours = sections[3];
  if (tours === undefined) {
    throw new Error("fixture section missing");
  }
  const verdict = tours.claims[0]?.verdicts[0];
  if (verdict === undefined) {
    throw new Error("fixture verdict missing");
  }
  assert.equal(verdict.excerpt.before.endsWith("\u{1f320} Starlight Hill Observatory runs "), true);
  assert.equal(verdict.excerpt.span, "free night-sky tours");
  assert.equal(verdict.excerpt.after, " every clear evening. Bring a coat.");
  assert.equal(verdict.passageId.includes(":"), true);
});

test("the fixture disclaimer label is always present", () => {
  assert.equal(FIXTURE_DISCLAIMER, "Fixture data, not model output");
});
