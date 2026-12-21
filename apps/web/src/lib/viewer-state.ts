/**
 * Pure viewer lifecycle state.
 *
 * Tokens make superseded requests harmless: late stream or evidence callbacks
 * are ignored rather than replacing a newer answer or selection. The reducer
 * never keeps a partial answer after an interruption.
 */

import type { EvidenceRecord, TransportCorpus, TransportResult } from "./viewer-types.ts";

export type ViewerPhase =
  "idle" | "requesting" | "answered" | "abstained" | "interrupted" | "failure";

export type EvidencePhase = "idle" | "loading" | "ready" | "error";

export interface EvidenceViewState {
  phase: EvidencePhase;
  citationIndex: number | null;
  record: EvidenceRecord | null;
  message: string | null;
  token: number;
}

export interface ViewerState {
  phase: ViewerPhase;
  question: string;
  submittedQuestion: string | null;
  corpus: TransportCorpus | null;
  result: TransportResult | null;
  message: string | null;
  requestToken: number;
  evidence: EvidenceViewState;
}

export type ViewerAction =
  | { type: "edit-question"; question: string }
  | { type: "start-request"; token: number; question: string }
  | { type: "receive-started"; token: number; corpus: TransportCorpus }
  | { type: "receive-result"; token: number; corpus: TransportCorpus; result: TransportResult }
  | { type: "interrupt"; token: number; message: string }
  | { type: "fail"; token: number; message: string }
  | { type: "select-citation"; index: number; token: number }
  | { type: "evidence-ready"; token: number; record: EvidenceRecord }
  | { type: "evidence-error"; token: number; message: string }
  | { type: "close-evidence" };

export function emptyEvidence(): EvidenceViewState {
  return {
    phase: "idle",
    citationIndex: null,
    record: null,
    message: null,
    token: 0,
  };
}

export function initialViewerState(question = ""): ViewerState {
  return {
    phase: "idle",
    question,
    submittedQuestion: null,
    corpus: null,
    result: null,
    message: null,
    requestToken: 0,
    evidence: emptyEvidence(),
  };
}

export function reduceViewer(state: ViewerState, action: ViewerAction): ViewerState {
  switch (action.type) {
    case "edit-question":
      return { ...state, question: action.question };
    case "start-request":
      return {
        ...state,
        phase: "requesting",
        question: action.question,
        submittedQuestion: action.question,
        corpus: null,
        result: null,
        message: null,
        requestToken: action.token,
        evidence: emptyEvidence(),
      };
    case "receive-started":
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      return { ...state, corpus: action.corpus };
    case "receive-result": {
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      return {
        ...state,
        phase: action.result.status === "answered" ? "answered" : "abstained",
        corpus: action.corpus,
        result: action.result,
        message: null,
        evidence: emptyEvidence(),
      };
    }
    case "interrupt":
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      return {
        ...state,
        phase: "interrupted",
        result: null,
        message: action.message,
        evidence: emptyEvidence(),
      };
    case "fail":
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      return {
        ...state,
        phase: "failure",
        result: null,
        message: action.message,
        evidence: emptyEvidence(),
      };
    case "select-citation": {
      if (state.phase !== "answered" || state.result?.status !== "answered") {
        return state;
      }
      if (!Number.isInteger(action.index) || action.index < 0) {
        return state;
      }
      if (action.index >= state.result.citations.length) {
        return state;
      }
      return {
        ...state,
        evidence: {
          phase: "loading",
          citationIndex: action.index,
          record: null,
          message: null,
          token: action.token,
        },
      };
    }
    case "evidence-ready":
      if (
        state.phase !== "answered" ||
        state.evidence.phase !== "loading" ||
        state.evidence.token !== action.token
      ) {
        return state;
      }
      return {
        ...state,
        evidence: {
          ...state.evidence,
          phase: "ready",
          record: action.record,
          message: null,
        },
      };
    case "evidence-error":
      if (
        state.phase !== "answered" ||
        state.evidence.phase !== "loading" ||
        state.evidence.token !== action.token
      ) {
        return state;
      }
      return {
        ...state,
        evidence: {
          ...state.evidence,
          phase: "error",
          record: null,
          message: action.message,
        },
      };
    case "close-evidence":
      if (state.phase !== "answered") {
        return state;
      }
      return { ...state, evidence: emptyEvidence() };
  }
}
