/**
 * Conversational transport types (Phase 06).
 *
 * The wire format is snake_case in contracts/conversation/v1. The viewer maps
 * it to camelCase at the parsing boundary so components never depend on raw
 * transport field names.
 */

export interface ConversationCorpus {
  name: string;
  manifestDigest: string;
  sourceCount: number;
  passageCount: number;
}

export interface ConversationModel {
  generatorVersion: string;
  policyVersion: string;
  threshold: number | null;
  selection: {
    alignmentVersion: string;
    maxWindowSentences: number;
    maxWindowCodePoints: number;
    maxCandidates: number;
  };
}

export interface ConversationStartedEvent {
  requestId: string;
  sessionId: string;
  turnId: string;
  seq: number;
  type: "started";
  corpus: ConversationCorpus;
  model: ConversationModel;
}

export type ProgressStage = "retrieving" | "drafting" | "verifying";

export interface ConversationProgressEvent {
  requestId: string;
  sessionId: string;
  turnId: string;
  seq: number;
  type: "progress";
  stage: ProgressStage;
  detail: Record<string, number>;
}

export interface ApprovedClaimView {
  claimId: string;
  text: string;
  citation: number;
  score: number;
}

export interface ConversationCitation {
  number: number;
  passageId: string;
  title: string;
  sourceUrl: string;
  start: number;
  end: number;
  score: number;
}

export interface ConversationResult {
  status: "answered" | "abstained" | "clarification_requested";
  reason?: string;
  message?: string;
  answerClaims: ApprovedClaimView[];
  citations: ConversationCitation[];
  draftClaimCount: number;
  withheldCounts: Record<string, number>;
}

export interface ConversationResultEvent {
  requestId: string;
  sessionId: string;
  turnId: string;
  seq: number;
  type: "result";
  result: ConversationResult;
}

export interface ConversationErrorEvent {
  requestId: string;
  sessionId: string;
  turnId: string;
  seq: number;
  type: "error";
  error: {
    code: string;
    message: string;
  };
}

export type ConversationEvent =
  | ConversationStartedEvent
  | ConversationProgressEvent
  | ConversationResultEvent
  | ConversationErrorEvent;

export type ConversationTerminal = ConversationResultEvent | ConversationErrorEvent;

export interface ParsedConversationStream {
  started: ConversationStartedEvent;
  progress: ConversationProgressEvent[];
  terminal: ConversationTerminal;
}
