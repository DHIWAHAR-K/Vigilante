"use client";

import { useId, useState, type FormEvent } from "react";

import { useConversation } from "@/components/use-conversation";
import type { ConversationTurnView } from "@/components/use-conversation";
import { safeHttpUrl } from "@/lib/viewer-url";

const MAX_QUESTION_CODE_POINTS = 500;

const STAGE_LABELS: Record<string, string> = {
  retrieving: "Retrieving passages",
  drafting: "Drafting claims",
  verifying: "Verifying claims",
};

const WITHHELD_LABELS: Record<string, string> = {
  contradicted_veto: "contradicted by the cited source",
  insufficient_evidence: "not settled by the cited source",
  below_support_threshold: "below the calibrated support threshold",
  composite_claim: "composite (withheld, not split)",
  overlength_evidence: "evidence too long to check",
  no_model_output: "the checker returned no output",
  unavailable: "checking unavailable",
};

export function ConversationView() {
  const conversation = useConversation();
  const state = conversation.state;
  const formId = useId();
  const [draft, setDraft] = useState("");

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    conversation.submitQuestion(draft);
    setDraft("");
  };

  const canSubmit =
    state.phase !== "requesting" &&
    draft.trim().length > 0 &&
    draft.length <= MAX_QUESTION_CODE_POINTS;

  return (
    <main className="viewer conversation">
      <header className="viewer-header">
        <div className="viewer-intro">
          <p className="eyebrow">Conversational mode · checked claims only</p>
          <h1>Ask, follow up, and see only supported claims.</h1>
          <p className="lede">
            Every follow-up retrieves fresh passages. Generated claims appear only after each one is
            independently rechecked against its cited source under the adopted evidence aggregation
            policy.
          </p>
        </div>
      </header>

      <section className="ask-panel" aria-label="Conversation controls">
        <form className="ask-form" id={formId} onSubmit={onSubmit}>
          <label className="ask-label" htmlFor="conversation-question">
            Question
          </label>
          <textarea
            id="conversation-question"
            className="ask-input"
            rows={2}
            maxLength={MAX_QUESTION_CODE_POINTS}
            placeholder="Ask about the corpus, then follow up…"
            value={draft}
            onChange={(event) => {
              setDraft(event.target.value);
            }}
          />
          <div className="ask-actions">
            <button className="ask-button" type="submit" disabled={!canSubmit}>
              {state.phase === "requesting" ? "Thinking…" : "Ask"}
            </button>
            {conversation.sessionId ? (
              <button
                className="ask-button secondary"
                type="button"
                onClick={conversation.resetConversation}
              >
                New conversation
              </button>
            ) : null}
          </div>
        </form>
        {state.phase === "requesting" ? (
          <p className="progress-line" role="status" aria-live="polite">
            {state.progress.map((stage) => STAGE_LABELS[stage] ?? stage).join(" · ") || "Starting"}
          </p>
        ) : null}
        {state.message ? <p className="failure-message">{state.message}</p> : null}
      </section>

      <section className="turn-list" aria-label="Conversation turns">
        {state.turns.map((turn, index) => (
          <TurnCard
            key={`${index}-${turn.question}`}
            turn={turn}
            onOpenEvidence={conversation.openEvidence}
          />
        ))}
      </section>

      {conversation.evidence || conversation.evidenceMessage ? (
        <section className="evidence-panel" aria-label="Cited evidence">
          <h2>Cited evidence</h2>
          {conversation.evidenceMessage ? (
            <p className="failure-message">{conversation.evidenceMessage}</p>
          ) : null}
          {conversation.evidence ? <EvidenceBlock record={conversation.evidence} /> : null}
        </section>
      ) : null}
    </main>
  );
}

function TurnCard({
  turn,
  onOpenEvidence,
}: {
  turn: ConversationTurnView;
  onOpenEvidence: (passageId: string) => void;
}) {
  const result = turn.result;
  return (
    <article className="turn">
      <h3 className="turn-question">{turn.question}</h3>
      {result === null ? null : result.status === "answered" ? (
        <>
          <ul className="claim-list">
            {result.answerClaims.map((claim) => (
              <li className="approved-claim" key={claim.claimId}>
                <span className="claim-text">{claim.text}</span>
                <button
                  className="citation-button"
                  type="button"
                  aria-label={`Open citation ${claim.citation}`}
                  onClick={() => {
                    const citation = turn.citations.find((item) => item.number === claim.citation);
                    if (citation) {
                      onOpenEvidence(citation.passageId);
                    }
                  }}
                >
                  {claim.citation}
                </button>
              </li>
            ))}
          </ul>
          <WithheldCounts counts={result.withheldCounts} />
        </>
      ) : result.status === "abstained" ? (
        <p className="abstention">
          No claim could be supported by freshly retrieved passages.
          <WithheldCounts counts={result.withheldCounts} inline />
        </p>
      ) : (
        <p className="clarification">{result.message}</p>
      )}
    </article>
  );
}

export function WithheldCounts({
  counts,
  inline,
}: {
  counts: Record<string, number>;
  inline?: boolean;
}) {
  const entries = Object.entries(counts).filter(([, count]) => count > 0);
  if (entries.length === 0) {
    return null;
  }
  return (
    <p className={inline ? "withheld-counts inline" : "withheld-counts"}>
      Withheld:{" "}
      {entries.map(([reason, count]) => `${count} ${WITHHELD_LABELS[reason] ?? reason}`).join("; ")}
    </p>
  );
}

function EvidenceBlock({ record }: { record: import("@/lib/viewer-types").EvidenceRecord }) {
  const safe = safeHttpUrl(record.sourceUrl);
  return (
    <blockquote className="evidence-context" aria-label="Exact cited text in context">
      <span>{record.before}</span>
      <mark>{record.text}</mark>
      <span>{record.after}</span>
      <footer className="evidence-footer">
        <span className="source-title">{record.title}</span>
        {safe === null ? (
          <span className="source-url">{record.sourceUrl}</span>
        ) : (
          <a className="source-link" href={safe} rel="noreferrer noopener" target="_blank">
            Open source
          </a>
        )}
      </footer>
    </blockquote>
  );
}
