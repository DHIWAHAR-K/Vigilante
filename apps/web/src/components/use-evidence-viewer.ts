"use client";

import { useCallback, useEffect, useReducer, useRef } from "react";

import { parseEvidencePayload, readNdjsonBody, TransportError } from "@/lib/viewer-ndjson";
import { verifyEvidence } from "@/lib/viewer-evidence";
import { reduceViewer, initialViewerState, type ViewerState } from "@/lib/viewer-state";

function askFailureMessage(status: number): string {
  if (status === 503) {
    return "Retrieval is unavailable. Start the local API and prepare its index.";
  }
  if (status === 422) {
    return "The question was not accepted.";
  }
  return "The retrieval service could not complete the request.";
}

function evidenceFailureMessage(status: number): string {
  if (status === 404) {
    return "The citation is not in the active index.";
  }
  if (status === 409) {
    return "The evidence did not verify against the canonical source.";
  }
  if (status === 503) {
    return "Retrieval is unavailable. The source text was not substituted.";
  }
  return "The evidence could not be loaded or verified.";
}

export interface EvidenceViewerController {
  state: ViewerState;
  editQuestion: (question: string) => void;
  submitQuestion: (question: string) => void;
  selectCitation: (index: number) => void;
  closeEvidence: () => void;
}

export function useEvidenceViewer(): EvidenceViewerController {
  const [state, dispatch] = useReducer(reduceViewer, initialViewerState());
  const requestToken = useRef(0);
  const evidenceToken = useRef(0);
  const askController = useRef<AbortController | null>(null);
  const evidenceController = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      askController.current?.abort();
      evidenceController.current?.abort();
    };
  }, []);

  const editQuestion = useCallback((question: string) => {
    dispatch({ type: "edit-question", question });
  }, []);

  const submitQuestion = useCallback((rawQuestion: string) => {
    const question = rawQuestion.trim();
    if (question.length === 0) {
      return;
    }
    askController.current?.abort();
    evidenceController.current?.abort();
    const token = requestToken.current + 1;
    requestToken.current = token;
    dispatch({ type: "start-request", token, question });

    const controller = new AbortController();
    askController.current = controller;

    void (async () => {
      try {
        const response = await fetch("/api/v1/ask", {
          method: "POST",
          headers: {
            Accept: "application/x-ndjson",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ question }),
          cache: "no-store",
          signal: controller.signal,
        });
        if (!response.ok) {
          if (!controller.signal.aborted) {
            dispatch({
              type: "fail",
              token,
              message: askFailureMessage(response.status),
            });
          }
          return;
        }
        if (response.body === null) {
          if (!controller.signal.aborted) {
            dispatch({
              type: "fail",
              token,
              message: "The retrieval service returned no response body.",
            });
          }
          return;
        }
        const parsed = await readNdjsonBody(response.body, (started) => {
          dispatch({ type: "receive-started", token, corpus: started.corpus });
        });
        if (controller.signal.aborted) {
          return;
        }
        if (parsed.terminal.type === "error") {
          dispatch({
            type: "fail",
            token,
            message: "The retrieval service could not produce an answer.",
          });
          return;
        }
        dispatch({
          type: "receive-result",
          token,
          corpus: parsed.started.corpus,
          result: parsed.terminal.result,
        });
      } catch (error) {
        if (controller.signal.aborted) {
          return;
        }
        if (error instanceof TransportError && error.kind === "incomplete") {
          dispatch({
            type: "interrupt",
            token,
            message: "The response was interrupted. No partial answer was kept.",
          });
          return;
        }
        if (error instanceof TransportError) {
          dispatch({
            type: "fail",
            token,
            message: "The response could not be read.",
          });
          return;
        }
        dispatch({
          type: "fail",
          token,
          message: "The retrieval service could not be reached.",
        });
      } finally {
        if (askController.current === controller) {
          askController.current = null;
        }
      }
    })();
  }, []);

  useEffect(() => {
    const evidence = state.evidence;
    if (
      state.phase !== "answered" ||
      state.result?.status !== "answered" ||
      evidence.phase !== "loading" ||
      evidence.citationIndex === null
    ) {
      return;
    }
    const citation = state.result.citations[evidence.citationIndex];
    if (citation === undefined) {
      dispatch({
        type: "evidence-error",
        token: evidence.token,
        message: "The selected citation was not available.",
      });
      return;
    }

    evidenceController.current?.abort();
    const controller = new AbortController();
    evidenceController.current = controller;
    const token = evidence.token;
    const expected =
      state.result.citations.length === 1
        ? { text: state.result.answer, sha256: state.result.answerSha256 }
        : undefined;

    void (async () => {
      try {
        const response = await fetch(
          `/api/v1/evidence?passage_id=${encodeURIComponent(citation.passageId)}`,
          {
            headers: { Accept: "application/json" },
            cache: "no-store",
            signal: controller.signal,
          },
        );
        if (!response.ok) {
          if (!controller.signal.aborted) {
            dispatch({
              type: "evidence-error",
              token,
              message: evidenceFailureMessage(response.status),
            });
          }
          return;
        }
        const record = parseEvidencePayload(await response.json());
        const verification = await verifyEvidence(citation, record, expected);
        if (controller.signal.aborted) {
          return;
        }
        if (!verification.match) {
          dispatch({
            type: "evidence-error",
            token,
            message: "Exact text match failed. The source text was not substituted.",
          });
          return;
        }
        dispatch({ type: "evidence-ready", token, record });
      } catch {
        if (!controller.signal.aborted) {
          dispatch({
            type: "evidence-error",
            token,
            message: "The evidence could not be loaded or verified.",
          });
        }
      } finally {
        if (evidenceController.current === controller) {
          evidenceController.current = null;
        }
      }
    })();

    return () => {
      controller.abort();
    };
  }, [state.phase, state.result, state.evidence]);

  const selectCitation = useCallback((index: number) => {
    evidenceController.current?.abort();
    const token = evidenceToken.current + 1;
    evidenceToken.current = token;
    dispatch({ type: "select-citation", index, token });
  }, []);

  const closeEvidence = useCallback(() => {
    evidenceController.current?.abort();
    dispatch({ type: "close-evidence" });
  }, []);

  return { state, editQuestion, submitQuestion, selectCitation, closeEvidence };
}
