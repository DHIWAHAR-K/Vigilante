/**
 * Cross-record validation rules for contract v1 — the TypeScript mirror of
 * api/app/validation.py. Both sides must reject and accept the same bundles.
 */

import Ajv2020 from "ajv/dist/2020";
import addFormats from "ajv-formats";

import schema from "../../../contracts/schema/v1.json";
import { codePointLength, sliceByCodePoints } from "../spans";
import type { Citation, FixtureBundle, Passage, VerdictStatus } from "./v1";

export class BundleValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BundleValidationError";
  }
}

const ajv = new Ajv2020({ allErrors: true });
addFormats(ajv);
const validateSchema = ajv.compile<FixtureBundle>(schema);

export function validateBundle(data: unknown): FixtureBundle {
  if (!validateSchema(data)) {
    const details = (validateSchema.errors ?? [])
      .slice(0, 5)
      .map((e) => `${e.instancePath || "<root>"}: ${e.message ?? "invalid"}`)
      .join("; ");
    throw new BundleValidationError(`schema violation: ${details}`);
  }
  const bundle = data;
  checkCrossRecordRules(bundle);
  return bundle;
}

function requireUnique(kind: string, ids: string[]): void {
  const seen = new Set<string>();
  for (const id of ids) {
    if (seen.has(id)) {
      throw new BundleValidationError(`duplicate ${kind} id '${id}'`);
    }
    seen.add(id);
  }
}

export function checkCitationSpan(start: number, end: number, textLength: number, context = ""): void {
  const where = context ? ` (${context})` : "";
  if (end <= start) {
    throw new BundleValidationError(`citation span [${start}, ${end}) is empty or inverted${where}`);
  }
  if (end > textLength) {
    throw new BundleValidationError(
      `citation span [${start}, ${end}) exceeds passage length ${textLength}${where}`,
    );
  }
}

function checkCrossRecordRules(bundle: FixtureBundle): void {
  requireUnique("question", bundle.questions.map((q) => q.id));
  requireUnique("passage", bundle.passages.map((p) => p.id));
  requireUnique("claim", bundle.claims.map((c) => c.id));

  for (const passage of bundle.passages) {
    if (passage.article_end <= passage.article_start) {
      throw new BundleValidationError(
        `passage '${passage.id}': article_end (${passage.article_end}) must be greater than article_start (${passage.article_start})`,
      );
    }
    const spanLength = passage.article_end - passage.article_start;
    if (spanLength !== codePointLength(passage.text)) {
      throw new BundleValidationError(
        `passage '${passage.id}': article span length (${spanLength}) does not match text length (${codePointLength(passage.text)})`,
      );
    }
  }

  const questionIds = new Set(bundle.questions.map((q) => q.id));
  const passageIds = new Set(bundle.passages.map((p) => p.id));
  const claimIds = new Set(bundle.claims.map((c) => c.id));
  const passagesById = new Map(bundle.passages.map((p) => [p.id, p]));

  for (const claim of bundle.claims) {
    if (!questionIds.has(claim.question_id)) {
      throw new BundleValidationError(
        `claim '${claim.id}': dangling question reference '${claim.question_id}'`,
      );
    }
    for (const citation of claim.citations) {
      if (!passageIds.has(citation.passage_id)) {
        throw new BundleValidationError(
          `claim '${claim.id}': dangling passage reference '${citation.passage_id}'`,
        );
      }
      const passage = passagesById.get(citation.passage_id) as Passage;
      checkCitationSpan(citation.start, citation.end, codePointLength(passage.text), claim.id);
    }
  }

  for (const verdict of bundle.verdicts) {
    if (!claimIds.has(verdict.claim_id)) {
      throw new BundleValidationError(`verdict for '${verdict.claim_id}': dangling claim reference`);
    }
    if (verdict.score !== undefined && !verdict.model_version) {
      throw new BundleValidationError(
        `verdict for '${verdict.claim_id}': model-scored verdicts require a model version`,
      );
    }
    if (verdict.model_version && verdict.score === undefined) {
      throw new BundleValidationError(
        `verdict for '${verdict.claim_id}': model-versioned verdicts require a score`,
      );
    }
  }

  for (const claimId of Object.keys(bundle.expected ?? {})) {
    if (!claimIds.has(claimId)) {
      throw new BundleValidationError(`expected label for '${claimId}': dangling claim reference`);
    }
  }
}

/** Return the cited span from passage text using code-point offsets. */
export function extractCitedText(passageText: string, citation: Citation): string {
  return sliceByCodePoints(passageText, citation.start, citation.end);
}

/** Verdicts as displayed: any claim without an explicit verdict is unverified. */
export function displayVerdicts(bundle: FixtureBundle): Record<string, VerdictStatus> {
  const shown: Record<string, VerdictStatus> = {};
  for (const claim of bundle.claims) {
    shown[claim.id] = "unverified";
  }
  for (const verdict of bundle.verdicts) {
    shown[verdict.claim_id] = verdict.status ?? "unverified";
  }
  return shown;
}
