"use client";

import { useMemo, useState } from "react";

import { parseConversationNdjson } from "@/lib/conversation-transport";
import { WithheldCounts } from "@/components/conversation-view";

/**
 * Synthetic conversation fixture: a hand-written golden stream, parsed by the
 * production transport parser and rendered by the production widgets. It
 * calls no API and is not linked from the live viewer.
 */
const FIXTURE_STREAM = `{"request_id":"fixture-request","session_id":"fixture-session","turn_id":"fixture-turn-1","seq":0,"type":"started","corpus":{"name":"vigilante-synthetic-retrieval-v2","manifest_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","source_count":9,"passage_count":21},"model":{"generator_version":"fixture","policy_version":"conversation-policy-1","threshold":0.52,"selection":{"alignment_version":"sentence-window-1","max_window_sentences":3,"max_window_code_points":240,"max_candidates":4}}}
{"request_id":"fixture-request","session_id":"fixture-session","turn_id":"fixture-turn-1","seq":1,"type":"progress","stage":"retrieving","detail":{"max_passages":5}}
{"request_id":"fixture-request","session_id":"fixture-session","turn_id":"fixture-turn-1","seq":2,"type":"progress","stage":"drafting","detail":{"evidence_count":2}}
{"request_id":"fixture-request","session_id":"fixture-session","turn_id":"fixture-turn-1","seq":3,"type":"progress","stage":"verifying","detail":{"draft_claim_count":3}}
{"request_id":"fixture-request","session_id":"fixture-session","turn_id":"fixture-turn-1","seq":4,"type":"result","result":{"status":"answered","answer_claims":[{"claim_id":"c1","text":"Starlight Hill Observatory opened in 1998 after a decade of planning.","citation":1,"score":0.97},{"claim_id":"c2","text":"Its first public night followed in 1999.","citation":2,"score":0.91}],"citations":[{"number":1,"passage_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:syn-observatory-history:0:69","title":"Starlight Hill Observatory: history and founding","source_url":"https://observatory.example.invalid/starlight-hill-history","start":0,"end":69,"score":12.5},{"number":2,"passage_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:syn-observatory-history:70:110","title":"Starlight Hill Observatory: history and founding","source_url":"https://observatory.example.invalid/starlight-hill-history","start":70,"end":110,"score":8.1}],"draft_claim_count":3,"withheld_counts":{"composite_claim":1}}}`;

const ABSTAINED_STREAM = `{"request_id":"fixture-request-2","session_id":"fixture-session","turn_id":"fixture-turn-2","seq":0,"type":"started","corpus":{"name":"vigilante-synthetic-retrieval-v2","manifest_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","source_count":9,"passage_count":21},"model":{"generator_version":"fixture","policy_version":"conversation-policy-1","threshold":0.52,"selection":{"alignment_version":"sentence-window-1","max_window_sentences":3,"max_window_code_points":240,"max_candidates":4}}}
{"request_id":"fixture-request-2","session_id":"fixture-session","turn_id":"fixture-turn-2","seq":1,"type":"progress","stage":"retrieving","detail":{"max_passages":5}}
{"request_id":"fixture-request-2","session_id":"fixture-session","turn_id":"fixture-turn-2","seq":2,"type":"progress","stage":"drafting","detail":{"evidence_count":2}}
{"request_id":"fixture-request-2","session_id":"fixture-session","turn_id":"fixture-turn-2","seq":3,"type":"progress","stage":"verifying","detail":{"draft_claim_count":2}}
{"request_id":"fixture-request-2","session_id":"fixture-session","turn_id":"fixture-turn-2","seq":4,"type":"result","result":{"status":"abstained","reason":"no_supported_claims","answer_claims":[],"citations":[],"draft_claim_count":2,"withheld_counts":{"contradicted_veto":1,"insufficient_evidence":1}}}`;

const INTERRUPTED_STREAM = `{"request_id":"fixture-request-3","session_id":"fixture-session","turn_id":"fixture-turn-3","seq":0,"type":"started","corpus":{"name":"vigilante-synthetic-retrieval-v2","manifest_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","source_count":9,"passage_count":21},"model":{"generator_version":"fixture","policy_version":"conversation-policy-1","threshold":0.52,"selection":{"alignment_version":"sentence-window-1","max_window_sentences":3,"max_window_code_points":240,"max_candidates":4}}}
{"request_id":"fixture-request-3","session_id":"fixture-session","turn_id":"fixture-turn-3","seq":1,"type":"progress","stage":"retrieving","detail":{"max_passages":5}}
{"request_id":"fixture-request-3","session_id":"fixture-session","turn_id":"fixture-turn-3","seq":2,"type":"progress","stage":"drafting","detail":{"evidence_count":2}}
{"request_id":"fixture-request-3","session_id":"fixture-session","turn_id":"fixture-turn-3","seq":3,"type":"error","error":{"code":"E_GENERATION_FAILED","message":"The turn failed before any claim was checked; nothing was shown."}}`;

const UNAVAILABLE_MESSAGE = "Conversation mode is unavailable. No adopted policy is active.";

const EVIDENCE_TEXT =
  "Starlight Hill Observatory opened in 1998 after a decade of planning. Its first public night followed in 1999. A granite marker lists the founding donors.";

export function ConversationFixture() {
  const answered = useMemo(() => parseConversationNdjson(FIXTURE_STREAM), []);
  const abstained = useMemo(() => parseConversationNdjson(ABSTAINED_STREAM), []);
  const interrupted = useMemo(() => parseConversationNdjson(INTERRUPTED_STREAM), []);
  const [openCitation, setOpenCitation] = useState<number | null>(1);
  const result = answered.terminal.type === "result" ? answered.terminal.result : null;
  const abstainResult = abstained.terminal.type === "result" ? abstained.terminal.result : null;
  const interruptError = interrupted.terminal.type === "error" ? interrupted.terminal.error : null;

  return (
    <main className="viewer conversation">
      <header className="viewer-header">
        <div className="viewer-intro">
          <p className="eyebrow">Static test fixture · not live verification</p>
          <h1>Conversation mode with synthetic material.</h1>
          <p className="lede">
            Hand-written golden streams rendered through the production parser and widgets,
            including the disabled state and an interruption. No API is called and no model ran; the
            passages are example.invalid sources.
          </p>
        </div>
      </header>

      <section className="turn-list" aria-label="Answered turn fixture">
        <article className="turn">
          <h3 className="turn-question">When did Starlight Hill Observatory open?</h3>
          {result === null ? null : (
            <>
              <ul className="claim-list">
                {result.answerClaims.map((claim) => (
                  <li className="approved-claim" key={claim.claimId}>
                    <span className="claim-text">{claim.text}</span>
                    <button
                      className="citation-button"
                      type="button"
                      aria-pressed={openCitation === claim.citation}
                      aria-label={`Open citation ${claim.citation}`}
                      onClick={() => {
                        setOpenCitation(claim.citation);
                      }}
                    >
                      {claim.citation}
                    </button>
                  </li>
                ))}
              </ul>
              <WithheldCounts counts={result.withheldCounts} />
            </>
          )}
        </article>
        <article className="turn">
          <h3 className="turn-question">Was it the first observatory on the coast?</h3>
          {abstainResult === null ? null : (
            <p className="abstention">
              No claim could be supported by freshly retrieved passages.
              <WithheldCounts counts={abstainResult.withheldCounts} inline />
            </p>
          )}
        </article>
        <article className="turn">
          <h3 className="turn-question">What engine handles most Copperline services?</h3>
          {interruptError === null ? null : (
            <p className="failure-message" role="alert">
              {interruptError.message}
            </p>
          )}
        </article>
      </section>

      <section className="ask-panel" aria-label="Disabled state fixture">
        <h2>Disabled state</h2>
        <p className="failure-message">{UNAVAILABLE_MESSAGE}</p>
        <p className="withheld-counts">
          The endpoint returns 503 while no adopted aggregation policy is active; the extractive
          surface is unchanged and nothing is served.
        </p>
      </section>

      <section className="evidence-panel" aria-label="Cited evidence fixture">
        <h2>Cited evidence</h2>
        <blockquote className="evidence-context" aria-label="Exact cited text in context">
          {openCitation === 1 ? (
            <>
              <mark>Starlight Hill Observatory opened in 1998 after a decade of planning.</mark>
              <span> {EVIDENCE_TEXT.slice(70)}</span>
            </>
          ) : (
            <>
              <span>Starlight Hill Observatory opened in 1998 after a decade of planning. </span>
              <mark>Its first public night followed in 1999.</mark>
              <span> A granite marker lists the founding donors.</span>
            </>
          )}
          <footer className="evidence-footer">
            <span className="source-title">Starlight Hill Observatory: history and founding</span>
            <span className="source-url">observatory.example.invalid/starlight-hill-history</span>
          </footer>
        </blockquote>
      </section>
    </main>
  );
}
