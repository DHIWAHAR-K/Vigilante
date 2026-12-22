"use client";

import Link from "next/link";
import { useId, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";

import { codePointLength } from "@/lib/code-points";
import { EXAMPLE_QUESTIONS } from "@/lib/viewer-examples";
import type { AnsweredResult, EvidenceRecord, TransportCitation } from "@/lib/viewer-types";
import type { EvidenceViewState } from "@/lib/viewer-state";
import { safeHttpUrl } from "@/lib/viewer-url";
import { ClaimCheck } from "@/components/claim-check";
import { useEvidenceViewer } from "@/components/use-evidence-viewer";

const MAX_QUESTION_CODE_POINTS = 500;

function HighlightedEvidence({
  before,
  text,
  after,
}: {
  before: string;
  text: string;
  after: string;
}) {
  return (
    <blockquote className="evidence-context" aria-label="Exact cited text in context">
      <span>{before}</span>
      <mark>{text}</mark>
      <span>{after}</span>
    </blockquote>
  );
}

function SourceLink({ title, sourceUrl }: { title: string; sourceUrl: string }) {
  const safe = safeHttpUrl(sourceUrl);
  if (safe === null) {
    return <span className="source-url">{sourceUrl}</span>;
  }
  return (
    <a
      className="source-link"
      href={safe}
      rel="noreferrer noopener"
      target="_blank"
      aria-label={`Open source: ${title}`}
    >
      Open source
    </a>
  );
}

function CitationButtons({
  citations,
  selectedIndex,
  evidenceId,
  onSelect,
  registerButton,
}: {
  citations: TransportCitation[];
  selectedIndex: number | null;
  evidenceId: string;
  onSelect: (index: number) => void;
  registerButton: (index: number, node: HTMLButtonElement | null) => void;
}) {
  return (
    <div className="citation-row">
      <span className="citation-label">Citations</span>
      <div className="citation-buttons">
        {citations.map((citation, index) => {
          const selected = selectedIndex === index;
          return (
            <button
              className="citation-button"
              key={citation.passageId}
              type="button"
              aria-label={`Citation ${index + 1}: ${citation.title}`}
              aria-controls={evidenceId}
              aria-pressed={selected}
              onClick={() => onSelect(index)}
              ref={(node) => {
                registerButton(index, node);
              }}
            >
              {index + 1}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function AnsweredWorkspace({
  result,
  submittedQuestion,
  evidence,
  onSelectCitation,
  onCloseEvidence,
  renderClaimCheck,
}: {
  result: AnsweredResult;
  submittedQuestion: string;
  evidence: EvidenceViewState;
  onSelectCitation: (index: number) => void;
  onCloseEvidence: () => void;
  /** Supplied by the live viewer only, so fixtures never call the verifier. */
  renderClaimCheck?: (record: EvidenceRecord) => ReactNode;
}) {
  const answerHeadingId = useId();
  const evidenceHeadingId = useId();
  const evidencePanelId = useId();
  const headingRef = useRef<HTMLHeadingElement | null>(null);
  const citationButtons = useRef<Map<number, HTMLButtonElement>>(new Map());
  const selectedIndex = evidence.citationIndex;
  const selectedCitation = selectedIndex === null ? undefined : result.citations[selectedIndex];
  const selectedTitle = selectedCitation?.title ?? "Evidence";

  useEffect(() => {
    if (selectedIndex === null || !window.matchMedia("(max-width: 760px)").matches) {
      return;
    }
    headingRef.current?.focus();
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, [selectedIndex]);

  const closeEvidence = () => {
    const returnIndex = selectedIndex;
    onCloseEvidence();
    if (returnIndex !== null) {
      window.requestAnimationFrame(() => {
        citationButtons.current.get(returnIndex)?.focus();
      });
    }
  };

  return (
    <div className="viewer-grid">
      <section className="panel answer-panel" aria-labelledby={answerHeadingId}>
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Retrieved answer</p>
            <h2 id={answerHeadingId}>Answer</h2>
          </div>
          <span className="badge badge-unverified">Unverified extract</span>
        </div>
        <p className="submitted-question">
          <span>Question</span> {submittedQuestion}
        </p>
        <p className="answer-text">{result.answer}</p>
        <p className="unverified-note">{result.note}</p>
        <CitationButtons
          citations={result.citations}
          selectedIndex={selectedIndex}
          evidenceId={evidencePanelId}
          onSelect={onSelectCitation}
          registerButton={(index, node) => {
            if (node === null) {
              citationButtons.current.delete(index);
            } else {
              citationButtons.current.set(index, node);
            }
          }}
        />
      </section>

      <aside
        className={`panel evidence-panel ${selectedIndex === null ? "is-empty" : "is-open"}`}
        id={evidencePanelId}
        aria-labelledby={evidenceHeadingId}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            closeEvidence();
          }
        }}
      >
        <button className="evidence-back" type="button" onClick={closeEvidence}>
          Back to answer
        </button>
        <p className="eyebrow">Selected source</p>
        <h2 id={evidenceHeadingId} ref={headingRef} tabIndex={-1}>
          {selectedIndex === null ? "Evidence" : selectedTitle}
        </h2>

        {selectedIndex === null ? (
          <p className="muted">Select a citation to reopen its exact source text.</p>
        ) : evidence.phase === "loading" ? (
          <div className="evidence-loading" role="status">
            <span className="loading-dot" aria-hidden="true" />
            Reopening the exact cited span from the active corpus.
          </div>
        ) : evidence.phase === "error" ? (
          <p className="evidence-error" role="alert">
            {evidence.message ?? "The evidence could not be verified."} No source text was
            substituted.
          </p>
        ) : evidence.phase === "ready" && evidence.record !== null ? (
          <div className="evidence-body">
            <div className="evidence-status">
              <span className="badge badge-match">Exact text match</span>
              <span className="evidence-source-label">Passage in source</span>
            </div>
            <HighlightedEvidence
              before={evidence.record.before}
              text={evidence.record.text}
              after={evidence.record.after}
            />
            <dl className="evidence-meta">
              <div>
                <dt>Passage ID</dt>
                <dd>
                  <code className="passage-id">{evidence.record.passageId}</code>
                </dd>
              </div>
            </dl>
            <div className="evidence-links">
              <SourceLink title={evidence.record.title} sourceUrl={evidence.record.sourceUrl} />
            </div>
            <p className="unverified-note">
              Matching text confirms the passage was reopened exactly. It does not establish factual
              support.
            </p>
            {renderClaimCheck?.(evidence.record)}
          </div>
        ) : (
          <p className="muted">The evidence response was not available.</p>
        )}
      </aside>
    </div>
  );
}

function StateCard({
  title,
  message,
  submittedQuestion,
  retry,
}: {
  title: string;
  message: string;
  submittedQuestion: string | null;
  retry?: () => void;
}) {
  return (
    <section className="panel state-card">
      <p className="eyebrow">Retrieval status</p>
      <h2>{title}</h2>
      {submittedQuestion === null ? null : (
        <p className="submitted-question">
          <span>Question</span> {submittedQuestion}
        </p>
      )}
      <p className="muted">{message}</p>
      {retry === undefined ? null : (
        <button className="button button-secondary" type="button" onClick={retry}>
          Retry question
        </button>
      )}
    </section>
  );
}

export function EvidenceViewer() {
  const { state, editQuestion, submitQuestion, selectCitation, closeEvidence } =
    useEvidenceViewer();
  const inputId = useId();
  const hintId = useId();
  const [inputError, setInputError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const trimmedQuestion = state.question.trim();
  const questionLength = codePointLength(trimmedQuestion);
  const questionValid = questionLength >= 1 && questionLength <= MAX_QUESTION_CODE_POINTS;

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!questionValid) {
      setInputError(`Enter a question between 1 and ${MAX_QUESTION_CODE_POINTS} code points.`);
      return;
    }
    setInputError(null);
    submitQuestion(trimmedQuestion);
  };

  const retryQuestion = () => {
    const question = state.submittedQuestion ?? state.question;
    if (question.trim().length > 0) {
      submitQuestion(question);
    }
  };

  const liveMessage =
    state.phase === "requesting"
      ? "Retrieving an answer."
      : state.phase === "answered"
        ? "Answer ready. Unverified extract."
        : state.phase === "abstained"
          ? "No lexical match. This is not an outage."
          : state.phase === "interrupted"
            ? "Response interrupted. No partial answer was kept."
            : state.phase === "failure"
              ? "The request failed."
              : "";

  return (
    <main className="viewer">
      <header className="viewer-header">
        <div className="viewer-intro">
          <p className="eyebrow">Vigilante · Phase 05</p>
          <h1>Ask once. Inspect the evidence.</h1>
          <p className="lede">
            A local extractive retrieval demo. Answers are retrieved text, not generated summaries
            or verified claims.
          </p>
        </div>
        <section className="corpus-card" aria-label="Active corpus">
          <p className="meta-label">Active corpus</p>
          {state.corpus === null ? (
            <p className="corpus-empty">Reported by the API when a request starts.</p>
          ) : (
            <>
              <p className="corpus-name">{state.corpus.name}</p>
              <p className="corpus-counts">
                {state.corpus.sourceCount} sources · {state.corpus.passageCount} passages
              </p>
            </>
          )}
        </section>
      </header>

      <section className="ask-panel" aria-labelledby="ask-heading">
        <div className="ask-heading-row">
          <div>
            <p className="eyebrow">One question</p>
            <h2 id="ask-heading">Inspect a cited passage</h2>
          </div>
          <Link className="fixture-link" href="/fixture">
            Annotated fixture examples (not live verification)
          </Link>
        </div>
        <form className="question-form" onSubmit={handleSubmit} noValidate>
          <label htmlFor={inputId}>Question</label>
          <div className="question-row">
            <input
              id={inputId}
              ref={inputRef}
              type="text"
              value={state.question}
              onChange={(event) => {
                editQuestion(event.target.value);
                if (inputError !== null) {
                  setInputError(null);
                }
              }}
              placeholder="Ask about the synthetic demo corpus"
              aria-describedby={hintId}
              aria-invalid={inputError === null ? undefined : true}
              autoComplete="off"
            />
            <button className="button button-primary" type="submit">
              Ask
            </button>
          </div>
          <div className="form-hint-row">
            <p id={hintId} className="form-hint">
              1-{MAX_QUESTION_CODE_POINTS} code points. The request uses the active corpus selected
              by the API.
            </p>
            <span className="code-point-count" aria-hidden="true">
              {questionLength}/{MAX_QUESTION_CODE_POINTS}
            </span>
          </div>
          {inputError === null ? null : (
            <p className="form-error" role="alert">
              {inputError}
            </p>
          )}
        </form>
        <div className="examples" aria-label="Synthetic example questions">
          <span className="examples-label">Synthetic examples</span>
          {EXAMPLE_QUESTIONS.map((example) => (
            <button
              className="example-button"
              key={example.question}
              type="button"
              aria-label={`${example.label}: ${example.question}`}
              onClick={() => {
                setInputError(null);
                editQuestion(example.question);
                inputRef.current?.focus();
              }}
            >
              {example.question}
            </button>
          ))}
        </div>
      </section>

      <p className="sr-only" role="status" aria-live="polite">
        {liveMessage}
      </p>

      {state.phase === "requesting" ? (
        <StateCard
          title="Retrieving"
          message="Waiting for one started event and one terminal result. No partial answer is shown."
          submittedQuestion={state.submittedQuestion}
        />
      ) : null}

      {state.phase === "answered" && state.result?.status === "answered" ? (
        <AnsweredWorkspace
          result={state.result}
          submittedQuestion={state.submittedQuestion ?? ""}
          evidence={state.evidence}
          onSelectCitation={selectCitation}
          onCloseEvidence={closeEvidence}
          renderClaimCheck={(record) =>
            state.corpus === null ? null : (
              <ClaimCheck
                key={`${record.passageId}:${record.textSha256}`}
                record={record}
                manifestDigest={state.corpus.manifestDigest}
              />
            )
          }
        />
      ) : null}

      {state.phase === "abstained" && state.result?.status === "abstained" ? (
        <StateCard
          title="No lexical match"
          message="The active corpus returned no positive lexical match. This is an abstention, not an outage, and no summary was generated."
          submittedQuestion={state.submittedQuestion}
        />
      ) : null}

      {state.phase === "interrupted" ? (
        <StateCard
          title="Response interrupted"
          message={
            state.message ??
            "The response ended before a complete answer. No partial answer was kept."
          }
          submittedQuestion={state.submittedQuestion}
          retry={retryQuestion}
        />
      ) : null}

      {state.phase === "failure" ? (
        <StateCard
          title="Request failed"
          message={
            state.message ??
            "The retrieval service could not complete the request. No answer was produced."
          }
          submittedQuestion={state.submittedQuestion}
          retry={retryQuestion}
        />
      ) : null}
    </main>
  );
}
