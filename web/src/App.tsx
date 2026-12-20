import { useEffect, useMemo, useState } from "react";

import { fetchFixtures, fetchHealth, type ConnectionState, type Health } from "./api";
import { displayVerdicts, extractCitedText } from "./contracts/validate";
import type { Citation, FixtureBundle } from "./contracts/v1";

export default function App() {
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const [health, setHealth] = useState<Health | null>(null);
  const [bundle, setBundle] = useState<FixtureBundle | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<Citation | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const h = await fetchHealth();
      if (cancelled) return;
      setHealth(h);
      setConnection(h ? "connected" : "unavailable");
      try {
        const b = await fetchFixtures();
        if (cancelled) return;
        setBundle(b);
        const first = b.claims.find((c) => c.citations.length > 0);
        setSelection(first ? first.citations[0] : null);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const verdicts = useMemo(() => (bundle ? displayVerdicts(bundle) : {}), [bundle]);
  const selectedPassage = bundle?.passages.find((p) => p.id === selection?.passage_id) ?? null;

  return (
    <main>
      <header>
        <h1>Vigilante — Phase 01 fixture view</h1>
        <ConnectionBadge state={connection} health={health} />
      </header>

      {error && <p role="alert">Failed to load fixtures: {error}</p>}
      {connection === "unavailable" && (
        <p role="alert">
          API unavailable. Start it with <code>make dev</code> at the repository root.
        </p>
      )}

      {bundle && (
        <>
          <section>
            <h2>Claims</h2>
            <ul className="claims">
              {bundle.claims.map((claim) => (
                <li key={claim.id}>
                  <strong>{claim.text}</strong>{" "}
                  <span className={`verdict verdict-${verdicts[claim.id]}`}>{verdicts[claim.id]}</span>{" "}
                  <span className="expected">expected: {bundle.expected[claim.id]}</span>
                  {claim.citations.length === 0 ? (
                    <span className="no-citation">no citation — insufficient evidence</span>
                  ) : (
                    <span className="citation-links">
                      {claim.citations.map((citation, i) => (
                        <button
                          key={i}
                          onClick={() => setSelection(citation)}
                          aria-label={`open citation ${i + 1} for claim ${claim.id}`}
                        >
                          [{i + 1}]
                        </button>
                      ))}
                    </span>
                  )}
                </li>
              ))}
            </ul>
          </section>

          {selectedPassage && selection && (
            <section>
              <h2>
                Cited passage{" "}
                <a href={selectedPassage.source_url} target="_blank" rel="noreferrer">
                  {selectedPassage.source_id}
                </a>
              </h2>
              <PassageText passage={selectedPassage.text} selection={selection} />
              <p className="meta">
                Cited span: “{extractCitedText(selectedPassage.text, selection)}” (
                {selection.start}–{selection.end}, code points, exclusive end; article offsets{" "}
                {selectedPassage.article_start}–{selectedPassage.article_end})
              </p>
            </section>
          )}
        </>
      )}
    </main>
  );
}

function ConnectionBadge({ state, health }: { state: ConnectionState; health: Health | null }) {
  return (
    <p className={`connection connection-${state}`}>
      API: {state}
      {health && <span> · schema {health.schema_version}</span>}
    </p>
  );
}

function PassageText({ passage, selection }: { passage: string; selection: Citation }) {
  const points = useMemo(() => Array.from(passage), [passage]);
  const before = points.slice(0, selection.start).join("");
  const cited = points.slice(selection.start, selection.end).join("");
  const after = points.slice(selection.end).join("");
  return (
    <p className="passage">
      {before}
      <mark>{cited}</mark>
      {after}
    </p>
  );
}
