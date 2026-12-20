/**
 * Pure view-model builder for the fixture page.
 *
 * This module has no React and no Node APIs so it can be exercised by the
 * Node test runner without a running API: the fixture page component simply
 * maps the sections below to markup.
 */
import { codePointLength, codePointSlice } from "./code-points.ts";
import type { Bundle, Verdict, VerdictLabel } from "./types.ts";

/** Label shown on every fixture page so output is never mistaken for model results. */
export const FIXTURE_DISCLAIMER = "Fixture data, not model output";

export interface ExcerptView {
  before: string;
  span: string;
  after: string;
}

export interface VerdictView {
  label: VerdictLabel;
  score: number;
  modelVersion: string;
  passageId: string;
  sourceUrl: string;
  excerpt: ExcerptView;
}

export interface ClaimView {
  id: string;
  text: string;
  verdicts: VerdictView[];
}

export interface SectionView {
  questionId: string;
  question: string;
  status: "answered" | "abstained";
  claims: ClaimView[];
}

export function buildSections(bundle: Bundle): SectionView[] {
  return bundle.questions.map((question) => ({
    questionId: question.id,
    question: question.text,
    status: question.status,
    claims: bundle.claims
      .filter((claim) => claim.question_id === question.id)
      .map((claim) => ({
        id: claim.id,
        text: claim.text,
        verdicts: bundle.verdicts
          .filter((verdict) => verdict.claim_id === claim.id)
          .map((verdict) => buildVerdictView(bundle, verdict)),
      })),
  }));
}

function buildVerdictView(bundle: Bundle, verdict: Verdict): VerdictView {
  const passage = bundle.passages.find((candidate) => candidate.id === verdict.passage_id);
  if (passage === undefined) {
    throw new Error(`unresolved passage ${verdict.passage_id}`);
  }
  return {
    label: verdict.label,
    score: verdict.score,
    modelVersion: verdict.model_version,
    passageId: verdict.passage_id,
    sourceUrl: passage.source_url,
    excerpt: {
      before: codePointSlice(passage.source_text, 0, passage.start),
      span: codePointSlice(passage.source_text, passage.start, passage.end),
      after: codePointSlice(passage.source_text, passage.end, codePointLength(passage.source_text)),
    },
  };
}
