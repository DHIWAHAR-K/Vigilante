/** Shared bundle types for schema version 1 (snake_case keys are the contract). */
export type QuestionStatus = "answered" | "abstained";
export type VerdictLabel = "supported" | "contradicted" | "insufficient";

export interface Question {
  id: string;
  text: string;
  status: QuestionStatus;
}

export interface Passage {
  id: string;
  snapshot_id: string;
  source_id: string;
  source_url: string;
  source_text: string;
  start: number;
  end: number;
  text: string;
  retrieval_score: number;
  retriever_version: string;
}

export interface Claim {
  id: string;
  question_id: string;
  text: string;
  passage_ids: string[];
}

export interface Verdict {
  claim_id: string;
  passage_id: string;
  label: VerdictLabel;
  score: number;
  model_version: string;
}

export interface Bundle {
  schema_version: string;
  questions: Question[];
  passages: Passage[];
  claims: Claim[];
  verdicts: Verdict[];
}
