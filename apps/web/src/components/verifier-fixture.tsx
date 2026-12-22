"use client";

import { useState } from "react";

import { ClaimResults } from "@/components/claim-check";
import { mixedDraft, mixedPassage, mixedResults, noneResults } from "@/lib/verify-fixture";

export function VerifierFixture() {
  const [mixed, setMixed] = useState(true);
  return (
    <main className="viewer">
      <header className="viewer-header">
        <div className="viewer-intro">
          <p className="eyebrow">Synthetic demo · not live verification</p>
          <h1>A mixed draft, checked against one passage.</h1>
          <p className="lede">
            Every verdict on this page was written by hand to show the interface. No model ran and
            no API is called.
          </p>
        </div>
      </header>
      <section className="panel claim-check" aria-label="Synthetic mixed-claim demo">
        <p className="eyebrow">Synthetic passage</p>
        <blockquote className="claim-span">{mixedPassage}</blockquote>
        <p className="meta-label">Draft, already split into claims</p>
        <ol className="fixture-draft">
          {mixedDraft.map((claim) => (
            <li key={claim}>{claim}</li>
          ))}
        </ol>
        <button className="button button-secondary" type="button" onClick={() => setMixed(!mixed)}>
          {mixed ? "Show the no-support case" : "Show the mixed draft"}
        </button>
        <ClaimResults results={mixed ? mixedResults : noneResults} citedText={mixedPassage} />
      </section>
    </main>
  );
}
