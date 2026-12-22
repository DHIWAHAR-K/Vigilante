"use client";

import { useEffect, useId, useReducer, useRef, useState, type FormEvent } from "react";

import type { EvidenceRecord } from "@/lib/viewer-types";
import {
  approvedPreview,
  initialVerifyState,
  reduceVerify,
  verifyFailureMessage,
} from "@/lib/verify-state";
import {
  buildRequest,
  MAX_CLAIMS,
  parseDraft,
  reconcileResponse,
  type ClaimResult,
} from "@/lib/verify-transport";

const CLIENT_TIMEOUT_MS = 15_000;

const REASON_TEXT: Record<string, string> = {
  supported_at_threshold: "Supported by this passage",
  contradicted: "Withheld: this passage conflicts with the claim",
  insufficient_evidence: "Withheld: this passage does not contain enough to support the claim",
  below_support_threshold: "Withheld: support is too weak to approve",
  support_gate_disabled: "Withheld: support approval is turned off",
  overlength_evidence: "Withheld: the passage and claim are too long to check without cutting",
  invalid_model_output: "Not checked: the verifier returned unusable output",
  no_model_output: "Not checked: the verifier returned no output",
  verdict_failed_contract: "Not checked: the verdict did not pass validation",
};

export function ClaimResults({
  results,
  citedText,
}: {
  results: ClaimResult[];
  citedText: string;
}) {
  const preview = approvedPreview(results);
  return (
    <div className="claim-results">
      <ul>
        {results.map((result) => (
          <li className={`claim-result claim-${result.label ?? "none"}`} key={result.claimId}>
            <p className="claim-input">
              <span>Your claim</span> {result.text}
            </p>
            <p className={`claim-decision claim-${result.decision}`}>
              {REASON_TEXT[result.reason]}
            </p>
            {result.label === "contradicted" || result.label === "insufficient" ? (
              <blockquote className="claim-span" aria-label="Cited span">
                {citedText}
              </blockquote>
            ) : null}
          </li>
        ))}
      </ul>
      <section className="approved-preview" aria-label="Approved preview">
        <p className="meta-label">Approved preview</p>
        {preview.statements.length === 0 ? (
          <p>No statement is approved, so the preview abstains.</p>
        ) : (
          preview.statements.map((statement) => <p key={statement.claimId}>{statement.text}</p>)
        )}
        <p className="muted">
          {preview.withheld} of {results.length} claims withheld.
        </p>
      </section>
      <p className="unverified-note">
        Each result compares one claim with one passage. It is not a judgment that the claim is true
        in general, and the verifier can be wrong.
      </p>
    </div>
  );
}

/** Live claim check for one reopened passage. Mount it keyed by passage and digest. */
export function ClaimCheck({
  record,
  manifestDigest,
}: {
  record: EvidenceRecord;
  manifestDigest: string;
}) {
  const [open, setOpen] = useState(false);
  const [state, dispatch] = useReducer(reduceVerify, undefined, initialVerifyState);
  const token = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const inputId = useId();
  const hintId = useId();

  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    if (open) {
      textareaRef.current?.focus();
    }
  }, [open]);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (state.phase === "checking") {
      return;
    }
    const draft = parseDraft(state.draft);
    if (!draft.ok) {
      dispatch({ type: "reject", message: draft.message });
      return;
    }
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    const requestToken = token.current + 1;
    token.current = requestToken;
    const claims = draft.claims.map((text, index) => ({
      claimId: `check-${requestToken}-${index + 1}`,
      text,
    }));
    dispatch({ type: "submit", token: requestToken, claims });
    try {
      const response = await fetch("/api/v1/verify", {
        method: "POST",
        headers: { Accept: "application/json", "Content-Type": "application/json" },
        body: buildRequest(claims, record.passageId),
        cache: "no-store",
        signal: AbortSignal.any([current.signal, AbortSignal.timeout(CLIENT_TIMEOUT_MS)]),
      });
      if (!response.ok) {
        dispatch({
          type: "fail",
          token: requestToken,
          message: verifyFailureMessage(response.status),
        });
        return;
      }
      const results = reconcileResponse(await response.json(), claims, {
        passageId: record.passageId,
        textSha256: record.textSha256,
        start: record.start,
        end: record.end,
        manifestDigest,
      });
      if (!current.signal.aborted) {
        dispatch({ type: "resolve", token: requestToken, results });
      }
    } catch {
      if (!current.signal.aborted) {
        dispatch({
          type: "fail",
          token: requestToken,
          message: "The claim check could not be completed. No decision is shown.",
        });
      }
    }
  };

  if (!open) {
    return (
      <button className="button button-secondary" type="button" onClick={() => setOpen(true)}>
        Check a claim
      </button>
    );
  }

  const checking = state.phase === "checking";
  return (
    <section className="claim-check" aria-label="Check a claim against this passage">
      <form onSubmit={(event) => void submit(event)} noValidate>
        <label htmlFor={inputId}>Check a claim</label>
        <textarea
          id={inputId}
          ref={textareaRef}
          rows={3}
          value={state.draft}
          aria-describedby={hintId}
          onChange={(event) => {
            controller.current?.abort();
            dispatch({ type: "edit", draft: event.target.value });
          }}
        />
        <p id={hintId} className="form-hint">
          Write a factual statement in your own words. One claim per line, up to {MAX_CLAIMS}. Only
          this passage is used.
        </p>
        <button className="button button-primary" type="submit" aria-disabled={checking}>
          {checking ? "Checking" : "Check against passage"}
        </button>
      </form>
      <p className="sr-only" role="status" aria-live="polite">
        {checking ? "Checking the claim." : state.phase === "done" ? "Claim check finished." : ""}
      </p>
      {state.phase === "editing" && state.message !== null ? (
        <p className="form-error" role="alert">
          {state.message}
        </p>
      ) : null}
      {state.phase === "done" ? (
        <ClaimResults results={state.results} citedText={record.text} />
      ) : null}
    </section>
  );
}
