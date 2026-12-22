/**
 * Strict parsing and reconciliation for POST /v1/verify.
 *
 * Nothing is shown as supported unless the whole response matches the request,
 * the reopened source span, the policy and an approved checkpoint. One wrong
 * field rejects every result.
 */

import { codePointLength } from "./code-points.ts";

export const POLICY_VERSION = "verification-policy-1";
export const MAX_CLAIMS = 5;
export const MAX_CLAIM_CODE_POINTS = 500;

export type Decision = "approved" | "withheld" | "unavailable";
export type VerdictLabel = "supported" | "contradicted" | "insufficient";

export interface Claim {
  claimId: string;
  text: string;
}

export interface VerifyContext {
  passageId: string;
  textSha256: string;
  start: number;
  end: number;
  manifestDigest: string;
}

export interface ClaimResult {
  claimId: string;
  text: string;
  decision: Decision;
  reason: string;
  label: VerdictLabel | null;
}

const REASONS: Record<string, { decision: Decision; labels: (VerdictLabel | null)[] } | undefined> =
  {
    supported_at_threshold: { decision: "approved", labels: ["supported"] },
    contradicted: { decision: "withheld", labels: ["contradicted"] },
    insufficient_evidence: { decision: "withheld", labels: ["insufficient"] },
    below_support_threshold: { decision: "withheld", labels: ["supported"] },
    support_gate_disabled: { decision: "withheld", labels: ["supported"] },
    overlength_evidence: { decision: "withheld", labels: [null] },
    invalid_model_output: { decision: "unavailable", labels: [null] },
    no_model_output: { decision: "unavailable", labels: [null] },
    verdict_failed_contract: { decision: "unavailable", labels: [null] },
  };

export class VerifyMismatch extends Error {}

export type DraftResult = { ok: true; claims: string[] } | { ok: false; message: string };

/** Split a user-segmented draft: one atomic claim per non-blank line. */
export function parseDraft(draft: string): DraftResult {
  const claims = draft
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (claims.length === 0) {
    return { ok: false, message: "Enter a claim to check." };
  }
  if (claims.length > MAX_CLAIMS) {
    return { ok: false, message: `Check at most ${MAX_CLAIMS} claims at a time.` };
  }
  if (claims.some((claim) => codePointLength(claim) > MAX_CLAIM_CODE_POINTS)) {
    return { ok: false, message: `Keep each claim within ${MAX_CLAIM_CODE_POINTS} characters.` };
  }
  return { ok: true, claims };
}

export function buildRequest(claims: readonly Claim[], passageId: string): string {
  return JSON.stringify({
    schema_version: "1",
    claims: claims.map((claim) => ({
      claim_id: claim.claimId,
      text: claim.text,
      passage_id: passageId,
    })),
  });
}

function ensure(condition: unknown): asserts condition {
  if (!condition) {
    throw new VerifyMismatch("The verification response did not match the request.");
  }
}

function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  ensure(typeof value === "object" && value !== null && !Array.isArray(value));
  const actual = Object.keys(value);
  ensure(actual.length === keys.length && keys.every((key) => actual.includes(key)));
  return value as Record<string, unknown>;
}

const RESPONSE_KEYS = [
  "schema_version",
  "request_id",
  "manifest_digest",
  "checkpoint_approved",
  "results",
];
const RESULT_KEYS = [
  "claim_id",
  "passage_id",
  "text_sha256",
  "start",
  "end",
  "model_version",
  "policy_version",
  "decision",
  "reason",
  "verdict",
];
const VERDICT_KEYS = ["claim_id", "passage_id", "label", "score", "model_version"];

export function reconcileResponse(
  payload: unknown,
  claims: readonly Claim[],
  context: VerifyContext,
): ClaimResult[] {
  const response = record(payload, RESPONSE_KEYS);
  ensure(response.schema_version === "1");
  ensure(typeof response.request_id === "string" && response.request_id.length > 0);
  ensure(response.manifest_digest === context.manifestDigest);
  ensure(response.checkpoint_approved === true);
  const results = response.results;
  ensure(Array.isArray(results) && results.length === claims.length);

  let modelVersion: string | null = null;
  return claims.map((claim, index) => {
    const result = record(results[index], RESULT_KEYS);
    ensure(result.claim_id === claim.claimId);
    ensure(result.passage_id === context.passageId);
    ensure(result.text_sha256 === context.textSha256);
    ensure(result.start === context.start && result.end === context.end);
    ensure(result.policy_version === POLICY_VERSION);
    const model = result.model_version;
    ensure(typeof model === "string" && model.length > 0);
    ensure(modelVersion === null || modelVersion === model);
    modelVersion = model;

    const reason = result.reason;
    ensure(typeof reason === "string" && Object.hasOwn(REASONS, reason));
    const rule = REASONS[reason];
    ensure(rule !== undefined && result.decision === rule.decision);

    let label: VerdictLabel | null = null;
    if (result.verdict !== null) {
      const verdict = record(result.verdict, VERDICT_KEYS);
      ensure(verdict.claim_id === claim.claimId && verdict.passage_id === context.passageId);
      ensure(verdict.model_version === model);
      const score = verdict.score;
      ensure(typeof score === "number" && score >= 0 && score <= 1);
      label = verdict.label as VerdictLabel;
    }
    ensure(rule.labels.includes(label));
    return { claimId: claim.claimId, text: claim.text, decision: rule.decision, reason, label };
  });
}
