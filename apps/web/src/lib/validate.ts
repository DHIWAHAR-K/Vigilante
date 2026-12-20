/**
 * Semantic validation of Vigilante evidence bundles.
 *
 * This module mirrors services/api/app/validate.py check for check and in
 * the same order, so both runtimes reject documents with identical error
 * codes and JSON Pointer paths. Offset arithmetic uses zero-based half-open
 * Unicode code point ranges with no normalization.
 */
import {
  BundleValidationError,
  E_DUPLICATE_ID,
  E_DUPLICATE_VERDICT,
  E_EXTRA_VERDICT,
  E_MISSING_VERDICT,
  E_NONFINITE,
  E_OFFSETS,
  E_PARSE,
  E_PASSAGE_ID,
  E_SCHEMA,
  E_SLICE,
  E_SOURCE_MISMATCH,
  E_STATUS,
  E_UNRESOLVED_REF,
  E_VERSION,
} from "./errors.ts";
import { codePointLength, codePointSlice } from "./code-points.ts";
import { validateAgainstSchema } from "./schema.ts";
import type { Bundle, Claim, Passage, Question, Verdict } from "./types.ts";

export type ValidationResult = { valid: true } | { valid: false; code: string; path: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function normalizePath(instancePath: string): string {
  return instancePath === "" ? "/" : instancePath;
}

/** Parse a bundle document, rejecting malformed JSON (including NaN literals). */
export function parseDocument(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    throw new BundleValidationError(E_PARSE, "/");
  }
}

/** Validate a parsed bundle against the schema and every semantic rule. */
export function check(data: unknown): void {
  if (isRecord(data) && "schema_version" in data && data["schema_version"] !== "1") {
    throw new BundleValidationError(E_VERSION, "/schema_version");
  }
  checkScoresFinite(data);
  if (!validateAgainstSchema(data)) {
    const first = validateAgainstSchema.errors?.[0];
    const instancePath = first ? first.instancePath : "";
    throw new BundleValidationError(E_SCHEMA, normalizePath(instancePath));
  }

  const bundle = data as Bundle;
  checkUniqueIds(bundle.questions, "questions");
  checkUniqueIds(bundle.passages, "passages");
  checkUniqueIds(bundle.claims, "claims");
  checkPassageIds(bundle.passages);
  checkSourceMetadata(bundle.passages);
  checkOffsets(bundle.passages);
  checkReferences(bundle.questions, bundle.passages, bundle.claims);
  checkVerdicts(bundle.passages, bundle.claims, bundle.verdicts);
  checkStatus(bundle.questions, bundle.claims);
}

/** Run the full pipeline and return a serializable result. */
export function validateDocument(text: string): ValidationResult {
  try {
    check(parseDocument(text));
  } catch (error) {
    if (error instanceof BundleValidationError) {
      return { valid: false, code: error.code, path: error.path };
    }
    throw error;
  }
  return { valid: true };
}

/**
 * Reject nonfinite scores before the schema runs. Runtimes disagree about
 * whether Infinity is a valid schema "number" (Ajv rejects it, jsonschema
 * accepts it), so both check finiteness first and report E_NONFINITE
 * identically.
 */
function checkScoresFinite(data: unknown): void {
  if (!isRecord(data)) {
    return;
  }
  const passages = data["passages"];
  if (Array.isArray(passages)) {
    passages.forEach((passage: unknown, i: number) => {
      if (isRecord(passage)) {
        const score = passage["retrieval_score"];
        if (typeof score === "number" && !Number.isFinite(score)) {
          throw new BundleValidationError(E_NONFINITE, `/passages/${i}/retrieval_score`);
        }
      }
    });
  }
  const verdicts = data["verdicts"];
  if (Array.isArray(verdicts)) {
    verdicts.forEach((verdict: unknown, i: number) => {
      if (isRecord(verdict)) {
        const score = verdict["score"];
        if (typeof score === "number" && !Number.isFinite(score)) {
          throw new BundleValidationError(E_NONFINITE, `/verdicts/${i}/score`);
        }
      }
    });
  }
}

function checkUniqueIds(items: Question[] | Passage[] | Claim[], kind: string): void {
  const seen = new Set<string>();
  items.forEach((item, i) => {
    if (seen.has(item.id)) {
      throw new BundleValidationError(E_DUPLICATE_ID, `/${kind}/${i}/id`);
    }
    seen.add(item.id);
  });
}

function checkPassageIds(passages: Passage[]): void {
  passages.forEach((passage, i) => {
    if (passage.snapshot_id.includes(":")) {
      throw new BundleValidationError(E_PASSAGE_ID, `/passages/${i}/snapshot_id`);
    }
    if (passage.source_id.includes(":")) {
      throw new BundleValidationError(E_PASSAGE_ID, `/passages/${i}/source_id`);
    }
    const expectedId = `${passage.snapshot_id}:${passage.source_id}:${passage.start}:${passage.end}`;
    if (passage.id !== expectedId) {
      throw new BundleValidationError(E_PASSAGE_ID, `/passages/${i}/id`);
    }
  });
}

function checkSourceMetadata(passages: Passage[]): void {
  // Nested maps keyed by snapshot then source: joined-string keys would let
  // ("a", "b\u0000c") and ("a\u0000b", "c") collapse into one identity.
  const seen = new Map<string, Map<string, { source_url: string; source_text: string }>>();
  passages.forEach((passage, i) => {
    let bySource = seen.get(passage.snapshot_id);
    if (bySource === undefined) {
      bySource = new Map<string, { source_url: string; source_text: string }>();
      seen.set(passage.snapshot_id, bySource);
    }
    const previous = bySource.get(passage.source_id);
    if (previous === undefined) {
      bySource.set(passage.source_id, {
        source_url: passage.source_url,
        source_text: passage.source_text,
      });
    } else if (previous.source_url !== passage.source_url) {
      throw new BundleValidationError(E_SOURCE_MISMATCH, `/passages/${i}/source_url`);
    } else if (previous.source_text !== passage.source_text) {
      throw new BundleValidationError(E_SOURCE_MISMATCH, `/passages/${i}/source_text`);
    }
  });
}

function checkOffsets(passages: Passage[]): void {
  passages.forEach((passage, i) => {
    const length = codePointLength(passage.source_text);
    if (passage.end > length) {
      throw new BundleValidationError(E_OFFSETS, `/passages/${i}/end`);
    }
    if (passage.start >= passage.end) {
      throw new BundleValidationError(E_OFFSETS, `/passages/${i}/start`);
    }
    if (passage.start < 0) {
      throw new BundleValidationError(E_OFFSETS, `/passages/${i}/start`);
    }
    if (codePointSlice(passage.source_text, passage.start, passage.end) !== passage.text) {
      throw new BundleValidationError(E_SLICE, `/passages/${i}/text`);
    }
  });
}

function checkReferences(questions: Question[], passages: Passage[], claims: Claim[]): void {
  const questionIds = new Set(questions.map((question) => question.id));
  const passageIds = new Set(passages.map((passage) => passage.id));
  claims.forEach((claim, i) => {
    if (!questionIds.has(claim.question_id)) {
      throw new BundleValidationError(E_UNRESOLVED_REF, `/claims/${i}/question_id`);
    }
    claim.passage_ids.forEach((passageId, j) => {
      if (!passageIds.has(passageId)) {
        throw new BundleValidationError(E_UNRESOLVED_REF, `/claims/${i}/passage_ids/${j}`);
      }
    });
  });
}

function checkVerdicts(passages: Passage[], claims: Claim[], verdicts: Verdict[]): void {
  const claimCitations = new Map(claims.map((claim) => [claim.id, new Set(claim.passage_ids)]));
  const passageIds = new Set(passages.map((passage) => passage.id));
  // Verdict pairs tracked as a nested map (claim -> cited passages), never as
  // joined strings, so IDs containing U+0000 cannot collide.
  const seenPairs = new Map<string, Set<string>>();
  const markPair = (claimId: string, passageId: string): boolean => {
    let cited = seenPairs.get(claimId);
    if (cited === undefined) {
      cited = new Set<string>();
      seenPairs.set(claimId, cited);
    }
    if (cited.has(passageId)) {
      return false;
    }
    cited.add(passageId);
    return true;
  };
  verdicts.forEach((verdict, i) => {
    if (!claimCitations.has(verdict.claim_id)) {
      throw new BundleValidationError(E_UNRESOLVED_REF, `/verdicts/${i}/claim_id`);
    }
    if (!passageIds.has(verdict.passage_id)) {
      throw new BundleValidationError(E_UNRESOLVED_REF, `/verdicts/${i}/passage_id`);
    }
    const cited = claimCitations.get(verdict.claim_id);
    if (cited !== undefined && !cited.has(verdict.passage_id)) {
      throw new BundleValidationError(E_EXTRA_VERDICT, `/verdicts/${i}/passage_id`);
    }
    if (!markPair(verdict.claim_id, verdict.passage_id)) {
      throw new BundleValidationError(E_DUPLICATE_VERDICT, `/verdicts/${i}`);
    }
  });
  claims.forEach((claim, i) => {
    claim.passage_ids.forEach((passageId, j) => {
      if (!seenPairs.get(claim.id)?.has(passageId)) {
        throw new BundleValidationError(E_MISSING_VERDICT, `/claims/${i}/passage_ids/${j}`);
      }
    });
  });
}

function checkStatus(questions: Question[], claims: Claim[]): void {
  const questionsWithClaims = new Set(claims.map((claim) => claim.question_id));
  questions.forEach((question, i) => {
    const hasClaims = questionsWithClaims.has(question.id);
    if (question.status === "answered" && !hasClaims) {
      throw new BundleValidationError(E_STATUS, `/questions/${i}`);
    }
    if (question.status === "abstained" && hasClaims) {
      throw new BundleValidationError(E_STATUS, `/questions/${i}`);
    }
  });
}
