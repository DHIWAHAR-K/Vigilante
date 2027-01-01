import Ajv2020 from "ajv/dist/2020.js";
import schema from "../../../contracts/v1/answer.schema.json";

export type Span = { start: number; end: number };
export type Source = {
  source_id: string;
  snapshot_id: string;
  title: string;
  url: string;
  text: string;
};
export type Passage = Span & {
  passage_id: string;
  source_id: string;
  retrieval_score: number;
};
export type Claim = { claim_id: string; text: string; passage_ids: string[] };
export type Verdict = {
  claim_id: string;
  passage_id: string;
  label: "supported" | "contradicted" | "insufficient" | "unchecked";
  confidence: number | null;
  model_version: string | null;
  evidence: Span | null;
};
export type Answer = {
  schema_version: "1.0";
  question: { question_id: string; text: string };
  outcome: "answered" | "insufficient_evidence";
  sources: Source[];
  passages: Passage[];
  claims: Claim[];
  verdicts: Verdict[];
};
const structural = new Ajv2020({
  strict: true,
  strictTypes: false,
  coerceTypes: false,
  useDefaults: false,
  removeAdditional: false,
}).compile<Answer>(schema);
function requireValid(condition: unknown): asserts condition {
  if (!condition) throw new Error("Invalid answer contract");
}
function validUnicode(value: unknown): void {
  if (typeof value === "string") {
    for (const point of value) {
      const code = point.codePointAt(0)!;
      requireValid(code < 0xd800 || code > 0xdfff);
    }
  } else if (Array.isArray(value)) value.forEach(validUnicode);
  else if (value && typeof value === "object")
    Object.values(value).forEach(validUnicode);
}
export function sliceCodePoints(
  text: string,
  start: number,
  end: number,
): string {
  return Array.from(text).slice(start, end).join("");
}
function unique<T>(items: T[], id: (item: T) => string): Map<string, T> {
  const result = new Map(items.map((item) => [id(item), item]));
  requireValid(result.size === items.length);
  return result;
}
function range(span: Span, start: number, end: number) {
  requireValid(
    Number.isSafeInteger(span.start) &&
      Number.isSafeInteger(span.end) &&
      start <= span.start &&
      span.start < span.end &&
      span.end <= end,
  );
}
export function validateAnswer(value: unknown): Answer {
  requireValid(structural(value));
  validUnicode(value);
  const sources = unique(value.sources, (item) => item.source_id);
  const passages = unique(value.passages, (item) => item.passage_id);
  unique(value.claims, (item) => item.claim_id);
  for (const passage of value.passages) {
    const source = sources.get(passage.source_id);
    requireValid(source);
    requireValid(Number.isFinite(passage.retrieval_score));
    range(passage, 0, Array.from(source.text).length);
  }
  const expected = new Set<string>();
  const pair = (claim: string, passage: string) =>
    JSON.stringify([claim, passage]);
  for (const claim of value.claims) {
    requireValid(
      claim.passage_ids.length &&
        new Set(claim.passage_ids).size === claim.passage_ids.length,
    );
    for (const id of claim.passage_ids) {
      requireValid(passages.has(id));
      expected.add(pair(claim.claim_id, id));
    }
  }
  for (const verdict of value.verdicts) {
    const key = pair(verdict.claim_id, verdict.passage_id);
    requireValid(expected.delete(key));
    const passage = passages.get(verdict.passage_id);
    requireValid(passage);
    if (verdict.label === "unchecked")
      requireValid(
        verdict.confidence === null &&
          verdict.model_version === null &&
          verdict.evidence === null,
      );
    else {
      requireValid(
        typeof verdict.confidence === "number" &&
          Number.isFinite(verdict.confidence) &&
          verdict.confidence >= 0 &&
          verdict.confidence <= 1 &&
          typeof verdict.model_version === "string",
      );
    }
    if (verdict.label === "supported" || verdict.label === "contradicted") {
      requireValid(verdict.evidence);
      range(verdict.evidence, passage.start, passage.end);
    } else requireValid(verdict.evidence === null);
  }
  requireValid(expected.size === 0);
  requireValid(
    value.outcome === "answered"
      ? value.claims.length > 0
      : value.claims.length === 0 && value.verdicts.length === 0,
  );
  return value;
}
