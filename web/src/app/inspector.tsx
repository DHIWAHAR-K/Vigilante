"use client";
import { useEffect, useRef, useState } from "react";
import { type Answer, sliceCodePoints, validateAnswer } from "../lib/contract";
import { fixtureIds, type FixtureId } from "../lib/fixtures";
type State =
  | { kind: "loading" }
  | { kind: "unavailable" }
  | { kind: "ready"; answer: Answer };
export default function Inspector() {
  const [fixture, setFixture] = useState<FixtureId>("supported");
  const [state, setState] = useState<State>({ kind: "loading" });
  const [citation, setCitation] = useState<string | null>(null);
  const generation = useRef(0);
  useEffect(() => {
    const controller = new AbortController();
    const current = ++generation.current;
    fetch(`/api/fixtures/${fixture}`, {
      signal: controller.signal,
      cache: "no-store",
    })
      .then(async (response) => {
        if (!response.ok) throw new Error("Unavailable");
        return validateAnswer(await response.json());
      })
      .then((answer) => {
        if (generation.current === current && !controller.signal.aborted)
          setState({ kind: "ready", answer });
      })
      .catch(() => {
        if (generation.current === current && !controller.signal.aborted)
          setState({ kind: "unavailable" });
      });
    return () => controller.abort();
  }, [fixture]);
  const answer = state.kind === "ready" ? state.answer : null;
  const claim =
    answer?.claims.find((item) =>
      item.passage_ids.some(
        (id) => JSON.stringify([item.claim_id, id]) === citation,
      ),
    ) ?? answer?.claims[0];
  const passageId =
    claim?.passage_ids.find(
      (id) => JSON.stringify([claim.claim_id, id]) === citation,
    ) ?? claim?.passage_ids[0];
  const passage = answer?.passages.find(
    (item) => item.passage_id === passageId,
  );
  const source = answer?.sources.find(
    (item) => item.source_id === passage?.source_id,
  );
  const verdict = answer?.verdicts.find(
    (item) =>
      item.claim_id === claim?.claim_id && item.passage_id === passageId,
  );
  return (
    <main>
      <header>
        <p className="eyebrow">VIGILANTE / CONTRACT INSPECTOR</p>
        <h1>Trace the citation.</h1>
        <p>Synthetic fixtures · Preassigned labels · Not live verification</p>
      </header>
      <label htmlFor="fixture">Fixture</label>{" "}
      <select
        id="fixture"
        value={fixture}
        onChange={(event) => {
          ++generation.current;
          setState({ kind: "loading" });
          setCitation(null);
          setFixture(event.target.value as FixtureId);
        }}
      >
        {fixtureIds.map((id) => (
          <option key={id} value={id}>
            {id}
          </option>
        ))}
      </select>
      <div role="status" aria-live="polite">
        {state.kind === "loading"
          ? "Loading fixture…"
          : state.kind === "unavailable"
            ? "Fixture unavailable. No validated answer is displayed."
            : answer?.outcome === "insufficient_evidence"
              ? "No evidence — no claims or verdicts."
              : "Validated synthetic fixture"}
      </div>
      {answer && (
        <>
          <section>
            <h2>Question</h2>
            <p>{answer.question.text}</p>
          </section>
          {answer.outcome === "answered" && (
            <div className="columns">
              <section>
                <h2>Claims & citations</h2>
                {answer.claims.map((item) => (
                  <article key={item.claim_id}>
                    <p>{item.text}</p>
                    <ul>
                      {item.passage_ids.map((id) => {
                        const result = answer.verdicts.find(
                          (v) =>
                            v.claim_id === item.claim_id && v.passage_id === id,
                        )!;
                        return (
                          <li key={id}>
                            <button
                              aria-pressed={
                                item.claim_id === claim?.claim_id &&
                                id === passageId
                              }
                              onClick={() =>
                                setCitation(JSON.stringify([item.claim_id, id]))
                              }
                            >
                              {id} · {result.label}
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  </article>
                ))}
              </section>
              <section aria-label="Selected citation">
                <h2>Exact cited passage</h2>
                {passage && source && verdict && (
                  <>
                    <p className={`label ${verdict.label}`}>
                      Preassigned label: {verdict.label}
                    </p>
                    <h3>{source.title}</h3>
                    <p className="metadata">
                      {source.source_id} / {source.snapshot_id} /{" "}
                      {passage.passage_id}
                      <br />
                      Code points [{passage.start}, {passage.end})
                    </p>
                    <p className="passage">
                      {verdict.evidence ? (
                        <>
                          {sliceCodePoints(
                            source.text,
                            passage.start,
                            verdict.evidence.start,
                          )}
                          <mark>
                            {sliceCodePoints(
                              source.text,
                              verdict.evidence.start,
                              verdict.evidence.end,
                            )}
                          </mark>
                          {sliceCodePoints(
                            source.text,
                            verdict.evidence.end,
                            passage.end,
                          )}
                        </>
                      ) : (
                        sliceCodePoints(source.text, passage.start, passage.end)
                      )}
                    </p>
                    <p>
                      {verdict.evidence
                        ? "Marked text is the exact evidence span."
                        : "No evidence span assigned."}
                    </p>
                    <p className="metadata">{source.url}</p>
                  </>
                )}
              </section>
            </div>
          )}
        </>
      )}
    </main>
  );
}
