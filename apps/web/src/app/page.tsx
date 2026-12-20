import Link from "next/link";

export default function HomePage() {
  return (
    <main className="home">
      <h1>Vigilante</h1>
      <p>Phase 01 foundation: shared validation contracts and a static fixture page.</p>
      <p>
        <Link href="/fixture">View the evidence fixture</Link>
      </p>
    </main>
  );
}
