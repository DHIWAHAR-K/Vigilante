"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import { ConversationTransportError, readConversationStream } from "@/lib/conversation-transport";
import type { ConversationCitation, ConversationResult } from "@/lib/conversation-types.ts";
import { parseEvidencePayload } from "@/lib/viewer-ndjson";
import type { EvidenceRecord } from "@/lib/viewer-types";

export type ConversationPhase =
  "idle" | "requesting" | "answered" | "abstained" | "clarification" | "interrupted" | "failure";

export interface ConversationTurnView {
  question: string;
  result: ConversationResult | null;
  citations: ConversationCitation[];
}

export interface ConversationState {
  phase: ConversationPhase;
  question: string;
  turns: ConversationTurnView[];
  progress: string[];
  message: string | null;
  requestToken: number;
}

type Action =
  | { type: "edit"; question: string }
  | { type: "start"; token: number; question: string }
  | { type: "progress"; token: number; stage: string }
  | {
      type: "finish";
      token: number;
      question: string;
      result: ConversationResult;
      citations: ConversationCitation[];
    }
  | { type: "interrupt"; token: number; message: string }
  | { type: "fail"; token: number; message: string }
  | { type: "reset" };

export const initialConversationState: ConversationState = {
  phase: "idle",
  question: "",
  turns: [],
  progress: [],
  message: null,
  requestToken: 0,
};

export function reduceConversation(state: ConversationState, action: Action): ConversationState {
  switch (action.type) {
    case "edit":
      return { ...state, question: action.question };
    case "start":
      return {
        ...state,
        phase: "requesting",
        question: action.question,
        progress: [],
        message: null,
        requestToken: action.token,
      };
    case "progress":
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      return { ...state, progress: [...state.progress, action.stage] };
    case "finish": {
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      const status = action.result.status;
      return {
        ...state,
        phase:
          status === "answered"
            ? "answered"
            : status === "clarification_requested"
              ? "clarification"
              : "abstained",
        turns: [
          ...state.turns,
          { question: action.question, result: action.result, citations: action.citations },
        ],
        progress: [],
        message: null,
      };
    }
    case "interrupt":
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      return { ...state, phase: "interrupted", progress: [], message: action.message };
    case "fail":
      if (state.phase !== "requesting" || state.requestToken !== action.token) {
        return state;
      }
      return { ...state, phase: "failure", progress: [], message: action.message };
    case "reset":
      return { ...initialConversationState };
  }
}

function failureMessage(status: number): string {
  if (status === 503) {
    return "Conversation mode is unavailable. No adopted policy is active.";
  }
  if (status === 422) {
    return "The question was not accepted.";
  }
  return "The conversation service could not complete the turn.";
}

export function useConversation() {
  const [state, dispatch] = useReducer(reduceConversation, initialConversationState);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [evidence, setEvidence] = useState<EvidenceRecord | null>(null);
  const [evidenceMessage, setEvidenceMessage] = useState<string | null>(null);
  const token = useRef(0);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      controller.current?.abort();
    };
  }, []);

  const submitQuestion = useCallback(
    (raw: string) => {
      const question = raw.trim();
      if (question.length === 0) {
        return;
      }
      controller.current?.abort();
      const next = token.current + 1;
      token.current = next;
      dispatch({ type: "start", token: next, question });
      const request = new AbortController();
      controller.current = request;

      void (async () => {
        try {
          const response = await fetch("/api/v1/conversation/turn", {
            method: "POST",
            headers: {
              Accept: "application/x-ndjson",
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              schema_version: "1",
              session_id: sessionId,
              question,
            }),
            cache: "no-store",
            signal: request.signal,
          });
          if (!response.ok) {
            if (!request.signal.aborted) {
              dispatch({ type: "fail", token: next, message: failureMessage(response.status) });
            }
            return;
          }
          if (response.body === null) {
            dispatch({
              type: "fail",
              token: next,
              message: "The conversation service returned no response body.",
            });
            return;
          }
          const parsed = await readConversationStream(response.body, (event) => {
            dispatch({ type: "progress", token: next, stage: event.stage });
          });
          if (request.signal.aborted) {
            return;
          }
          if (!sessionId) {
            setSessionId(parsed.started.sessionId);
          }
          if (parsed.terminal.type === "error") {
            dispatch({
              type: "fail",
              token: next,
              message: parsed.terminal.error.message,
            });
            return;
          }
          dispatch({
            type: "finish",
            token: next,
            question,
            result: parsed.terminal.result,
            citations: parsed.terminal.result.citations,
          });
        } catch (error) {
          if (request.signal.aborted) {
            return;
          }
          if (error instanceof ConversationTransportError && error.kind === "incomplete") {
            dispatch({
              type: "interrupt",
              token: next,
              message: "The response was interrupted. No answer was kept.",
            });
            return;
          }
          dispatch({
            type: "fail",
            token: next,
            message: "The conversation service could not be reached.",
          });
        } finally {
          if (controller.current === request) {
            controller.current = null;
          }
        }
      })();
    },
    [sessionId],
  );

  const resetConversation = useCallback(() => {
    controller.current?.abort();
    setSessionId(null);
    setEvidence(null);
    setEvidenceMessage(null);
    dispatch({ type: "reset" });
  }, []);

  const openEvidence = useCallback(async (passageId: string) => {
    setEvidence(null);
    setEvidenceMessage(null);
    try {
      const response = await fetch(`/api/v1/evidence?passage_id=${encodeURIComponent(passageId)}`, {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!response.ok) {
        setEvidenceMessage("The citation could not be opened from the active index.");
        return;
      }
      setEvidence(parseEvidencePayload(await response.json()));
    } catch {
      setEvidenceMessage("The citation could not be opened.");
    }
  }, []);

  return {
    state,
    sessionId,
    submitQuestion,
    resetConversation,
    openEvidence,
    evidence,
    evidenceMessage,
  };
}
