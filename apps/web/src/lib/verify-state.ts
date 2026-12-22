/** Pure state for one claim check. Stale tokens never change what is shown. */

import type { Claim, ClaimResult } from "./verify-transport.ts";

export type VerifyState =
  | { phase: "editing"; draft: string; token: number; message: string | null }
  | { phase: "checking"; draft: string; token: number; claims: Claim[] }
  | { phase: "done"; draft: string; token: number; results: ClaimResult[] };

export type VerifyAction =
  | { type: "edit"; draft: string }
  | { type: "submit"; token: number; claims: Claim[] }
  | { type: "resolve"; token: number; results: ClaimResult[] }
  | { type: "reject"; message: string }
  | { type: "fail"; token: number; message: string };

export function initialVerifyState(): VerifyState {
  return { phase: "editing", draft: "", token: 0, message: null };
}

export function reduceVerify(state: VerifyState, action: VerifyAction): VerifyState {
  switch (action.type) {
    case "edit":
      // Any edit drops earlier decisions and orphans an in-flight request.
      return { phase: "editing", draft: action.draft, token: state.token, message: null };
    case "reject":
      return { phase: "editing", draft: state.draft, token: state.token, message: action.message };
    case "submit":
      return { phase: "checking", draft: state.draft, token: action.token, claims: action.claims };
    case "resolve":
      return state.phase === "checking" && state.token === action.token
        ? { phase: "done", draft: state.draft, token: state.token, results: action.results }
        : state;
    case "fail":
      return state.phase === "checking" && state.token === action.token
        ? { phase: "editing", draft: state.draft, token: state.token, message: action.message }
        : state;
  }
}

export function verifyFailureMessage(status: number): string {
  if (status === 503) {
    return "Claim checking is unavailable; no approved verifier is active.";
  }
  if (status === 504) {
    return "The claim check timed out. Try again.";
  }
  if (status === 404 || status === 409) {
    return "The cited source changed or could not be verified. Ask the question again.";
  }
  if (status === 422) {
    return "The claim was not accepted.";
  }
  return "The claim check could not be completed.";
}

/** Only approved statements survive; everything else is counted as withheld. */
export function approvedPreview(results: readonly ClaimResult[]): {
  statements: ClaimResult[];
  withheld: number;
} {
  const statements = results.filter((result) => result.decision === "approved");
  return { statements, withheld: results.length - statements.length };
}
