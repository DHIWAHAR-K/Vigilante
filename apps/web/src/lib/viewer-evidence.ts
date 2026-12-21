/** Evidence reconciliation: a match label is shown only after this passes. */

import type { EvidenceRecord, TransportCitation } from "./viewer-types.ts";

export interface EvidenceExpectation {
  text: string;
  sha256: string;
}

export interface EvidenceVerification {
  match: boolean;
  reason: string;
}

export async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/**
 * Reconcile a returned evidence record with the citation that requested it.
 *
 * The API already verifies the canonical source. The browser additionally
 * checks that the record still belongs to the selected full passage ID, has
 * the same offsets and source identity, and that its text matches its digest.
 * When an expected answer is available, the text and digest must match that too.
 */
export async function verifyEvidence(
  citation: TransportCitation,
  evidence: EvidenceRecord,
  expected?: EvidenceExpectation,
): Promise<EvidenceVerification> {
  if (evidence.passageId !== citation.passageId) {
    return { match: false, reason: "Passage identity did not match the citation." };
  }
  if (evidence.start !== citation.start || evidence.end !== citation.end) {
    return { match: false, reason: "Evidence offsets did not match the citation." };
  }
  if (evidence.start < 0 || evidence.end <= evidence.start) {
    return { match: false, reason: "Evidence offsets were not a valid half-open span." };
  }
  if (evidence.sourceUrl !== citation.sourceUrl || evidence.title !== citation.title) {
    return { match: false, reason: "Evidence source identity did not match the citation." };
  }
  if (!evidence.passageId.startsWith(`${evidence.snapshotId}:${evidence.sourceId}:`)) {
    return { match: false, reason: "Evidence identity fields were inconsistent." };
  }
  const computed = await sha256Hex(evidence.text);
  if (computed !== evidence.textSha256) {
    return { match: false, reason: "Evidence text did not match its digest." };
  }
  if (expected !== undefined) {
    if (evidence.text !== expected.text || evidence.textSha256 !== expected.sha256) {
      return { match: false, reason: "Evidence text did not match the selected answer." };
    }
  }
  return { match: true, reason: "Exact text match." };
}
