"use client";

import { useState } from "react";

import { AnsweredWorkspace } from "@/components/evidence-viewer";
import { emptyEvidence, type EvidenceViewState } from "@/lib/viewer-state";
import type { AnsweredResult, EvidenceRecord } from "@/lib/viewer-types";

const fixtureAnswer = "Starlight Hill Observatory opened in 1998 after a decade of planning.";

const firstCitation = {
  passageId: "a".repeat(64) + ":syn-observatory-history:0:69",
  title: "Starlight Hill Observatory: history and founding",
  sourceUrl: "https://observatory.example.invalid/starlight-hill-history",
  start: 0,
  end: 69,
  score: 12.5,
};

const secondCitation = {
  passageId: "a".repeat(64) + ":syn-observatory-history:70:110",
  title: "Starlight Hill Observatory: history and founding",
  sourceUrl: "https://observatory.example.invalid/starlight-hill-history",
  start: 70,
  end: 110,
  score: 8,
};

const result: AnsweredResult = {
  status: "answered",
  mode: "extractive",
  answer: fixtureAnswer,
  answerSha256: "f9b818cd3964dd6729764baa10bfdfa97bd72652212b94131228c683b10c0f1d",
  citations: [firstCitation, secondCitation],
  rankerVersion: "bm25-1",
  note: "Unverified extract: lexical overlap does not imply support; no verifier exists yet.",
};

const firstEvidence: EvidenceRecord = {
  passageId: firstCitation.passageId,
  snapshotId: "a".repeat(64),
  sourceId: "syn-observatory-history",
  title: firstCitation.title,
  sourceUrl: firstCitation.sourceUrl,
  start: firstCitation.start,
  end: firstCitation.end,
  text: fixtureAnswer,
  textSha256: "f9b818cd3964dd6729764baa10bfdfa97bd72652212b94131228c683b10c0f1d",
  before: "",
  after: " Its first public night followed in 1999.",
};

const secondEvidence: EvidenceRecord = {
  passageId: secondCitation.passageId,
  snapshotId: "a".repeat(64),
  sourceId: "syn-observatory-history",
  title: secondCitation.title,
  sourceUrl: secondCitation.sourceUrl,
  start: secondCitation.start,
  end: secondCitation.end,
  text: "Its first public night followed in 1999.",
  textSha256: "7cf3e9bcef1228ec88378e08314640670664788087e9cbc123b2be9198c9ad1a",
  before: "Starlight Hill Observatory opened in 1998 after a decade of planning. ",
  after: "",
};

const fixtureEvidence = [firstEvidence, secondEvidence];

export function ViewerFixture() {
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);

  const evidence: EvidenceViewState =
    selectedIndex === null
      ? emptyEvidence()
      : {
          phase: "ready",
          citationIndex: selectedIndex,
          record: fixtureEvidence[selectedIndex] ?? null,
          message: null,
          token: selectedIndex + 1,
        };

  return (
    <main className="viewer">
      <header className="viewer-header">
        <div className="viewer-intro">
          <p className="eyebrow">Static test fixture · not live verification</p>
          <h1>Two citations, one synthetic source.</h1>
          <p className="lede">
            This labeled fixture exercises the evidence workspace at two offsets of the same
            article. It does not call the retrieval API and is not linked from the live viewer.
          </p>
        </div>
      </header>

      <section className="ask-panel" aria-label="Fixture notice">
        <p className="eyebrow">Fixture data only</p>
        <h2>Same article, different numbered spans</h2>
        <p className="muted">
          Select citation 1 or 2 to verify that the panel title and highlighted passage change while
          the submitted question stays on screen.
        </p>
      </section>

      <AnsweredWorkspace
        result={result}
        submittedQuestion="When did Starlight Hill Observatory open?"
        evidence={evidence}
        onSelectCitation={setSelectedIndex}
        onCloseEvidence={() => {
          setSelectedIndex(null);
        }}
      />
    </main>
  );
}
