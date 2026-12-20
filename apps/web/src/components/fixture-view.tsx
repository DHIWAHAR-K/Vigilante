import { FIXTURE_DISCLAIMER } from "@/lib/render-tree";
import type { ClaimView, SectionView, VerdictView } from "@/lib/render-tree";

export function FixtureView({ sections }: { sections: SectionView[] }) {
  return (
    <main className="fixture">
      <header className="fixture-header">
        <h1>Vigilante — evidence fixture</h1>
        <p className="disclaimer">{FIXTURE_DISCLAIMER}</p>
      </header>
      {sections.map((section) => (
        <section className="question" key={section.questionId}>
          <div className="question-heading">
            <h2>{section.question}</h2>
            <span className={`status status-${section.status}`}>{section.status}</span>
          </div>
          {section.status === "abstained" ? (
            <p className="abstention">Abstained — no claims asserted for this question.</p>
          ) : (
            section.claims.map((claim) => <ClaimCard claim={claim} key={claim.id} />)
          )}
        </section>
      ))}
    </main>
  );
}

function ClaimCard({ claim }: { claim: ClaimView }) {
  return (
    <article className="claim">
      <h3>{claim.text}</h3>
      {claim.verdicts.map((verdict, index) => (
        <VerdictCard key={index} verdict={verdict} />
      ))}
    </article>
  );
}

function VerdictCard({ verdict }: { verdict: VerdictView }) {
  return (
    <div className="verdict">
      <p className="annotation">
        <span className={`label label-${verdict.label}`}>{verdict.label}</span>
        <span className="score">score {verdict.score.toFixed(2)}</span>
        <span className="model-version">annotated by {verdict.modelVersion}</span>
      </p>
      <blockquote className="excerpt">
        {verdict.excerpt.before}
        <mark>{verdict.excerpt.span}</mark>
        {verdict.excerpt.after}
        <footer>
          <a href={verdict.sourceUrl} rel="noreferrer">
            {verdict.sourceUrl}
          </a>{" "}
          · passage {verdict.passageId}
        </footer>
      </blockquote>
    </div>
  );
}
