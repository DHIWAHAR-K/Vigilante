import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { mixedResults, noneResults } from "../src/lib/verify-fixture.ts";
import {
  approvedPreview,
  initialVerifyState,
  reduceVerify,
  verifyFailureMessage,
} from "../src/lib/verify-state.ts";
import {
  buildRequest,
  parseDraft,
  reconcileResponse,
  VerifyMismatch,
  type Claim,
  type VerifyContext,
} from "../src/lib/verify-transport.ts";

const examples = new URL("../../../contracts/verification/v1/examples/", import.meta.url);
const load = (name: string) => JSON.parse(readFileSync(new URL(name, examples), "utf8"));
const request = load("request.json");
const response = load("response.json");

// The last golden claim cites a second passage, so the UI cases use the first three.
const claims: Claim[] = request.claims
  .slice(0, 3)
  .map((claim: { claim_id: string; text: string }) => ({
    claimId: claim.claim_id,
    text: claim.text,
  }));
const first = response.results[0];
const context: VerifyContext = {
  passageId: first.passage_id,
  textSha256: first.text_sha256,
  start: first.start,
  end: first.end,
  manifestDigest: response.manifest_digest,
};
const payload = () => structuredClone({ ...response, results: response.results.slice(0, 3) });

test("a golden response reconciles and only support is previewed", () => {
  const results = reconcileResponse(payload(), claims, context);
  assert.deepEqual(
    results.map((result) => result.decision),
    ["approved", "withheld", "withheld"],
  );
  const preview = approvedPreview(results);
  assert.deepEqual(
    preview.statements.map((statement) => statement.text),
    [claims[0]?.text],
  );
  assert.equal(preview.withheld, 2);
  assert.equal(JSON.parse(buildRequest(claims, context.passageId)).claims.length, 3);
});

test("any mismatch rejects the whole response", () => {
  const changes: ((value: ReturnType<typeof payload>) => void)[] = [
    (value) => (value.checkpoint_approved = false),
    (value) => (value.manifest_digest = "0".repeat(64)),
    (value) => (value.results[0].claim_id = "other"),
    (value) => (value.results[2].passage_id = "other"),
    (value) => (value.results[0].text_sha256 = "0".repeat(64)),
    (value) => (value.results[0].start += 1),
    (value) => (value.results[0].policy_version = "verification-policy-0"),
    (value) => (value.results[1].model_version = "another-model"),
    (value) => (value.results[1].decision = "approved"),
    (value) => (value.results[0].verdict.label = "insufficient"),
    (value) => (value.results[0].verdict = null),
    (value) => (value.results[0].reason = "toString"),
    (value) => (value.results[0].extra = true),
    (value) => value.results.reverse(),
    (value) => value.results.pop(),
  ];
  for (const change of changes) {
    const value = payload();
    change(value);
    assert.throws(() => reconcileResponse(value, claims, context), VerifyMismatch);
  }
  assert.throws(() => reconcileResponse(load("unavailable.json"), claims, context), VerifyMismatch);
});

test("drafts are bounded and counted in code points", () => {
  assert.deepEqual(parseDraft(" one \n\n two "), { ok: true, claims: ["one", "two"] });
  assert.equal(parseDraft("  \n ").ok, false);
  assert.equal(parseDraft("a\nb\nc\nd\ne\nf").ok, false);
  assert.equal(parseDraft("🌿".repeat(500)).ok, true);
  assert.equal(parseDraft("🌿".repeat(501)).ok, false);
});

test("edits, retries and out-of-order responses never show stale decisions", () => {
  const results = reconcileResponse(payload(), claims, context);
  let state = reduceVerify(initialVerifyState(), { type: "edit", draft: "claim" });
  state = reduceVerify(state, { type: "submit", token: 1, claims });
  state = reduceVerify(state, { type: "edit", draft: "changed" });
  assert.equal(reduceVerify(state, { type: "resolve", token: 1, results }).phase, "editing");

  state = reduceVerify(state, { type: "submit", token: 2, claims });
  assert.equal(reduceVerify(state, { type: "resolve", token: 1, results }), state);
  const failed = reduceVerify(state, {
    type: "fail",
    token: 2,
    message: verifyFailureMessage(504),
  });
  assert.equal(failed.phase, "editing");
  assert.equal("results" in failed, false);

  state = reduceVerify(failed, { type: "submit", token: 3, claims });
  assert.equal("results" in state, false);
  state = reduceVerify(state, { type: "resolve", token: 3, results });
  assert.equal(state.phase, "done");
  assert.equal("results" in reduceVerify(state, { type: "edit", draft: "x" }), false);
});

test("zero approvals abstain and the synthetic demo stays consistent", () => {
  assert.equal(approvedPreview(mixedResults).statements.length, 1);
  assert.deepEqual(approvedPreview(noneResults), { statements: [], withheld: 2 });
  assert.match(verifyFailureMessage(503), /no approved verifier/);
});
