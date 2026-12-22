/** Hand-written results for the labeled synthetic demo. No model produced them. */

import type { ClaimResult } from "./verify-transport.ts";

export const mixedPassage = "Starlight Hill Observatory opened in 1998 after a decade of planning.";

export const mixedDraft = [
  "The observatory on Starlight Hill first opened in 1998.",
  "Starlight Hill Observatory opened in 1989.",
  "Starlight Hill Observatory was paid for by local donations.",
];

export const mixedResults: ClaimResult[] = [
  {
    claimId: "demo-1",
    text: mixedDraft[0] ?? "",
    decision: "approved",
    reason: "supported_at_threshold",
    label: "supported",
  },
  {
    claimId: "demo-2",
    text: mixedDraft[1] ?? "",
    decision: "withheld",
    reason: "contradicted",
    label: "contradicted",
  },
  {
    claimId: "demo-3",
    text: mixedDraft[2] ?? "",
    decision: "withheld",
    reason: "insufficient_evidence",
    label: "insufficient",
  },
];

export const noneResults: ClaimResult[] = mixedResults.slice(1);
