import { readFileSync } from "node:fs";
import path from "node:path";
import { FixtureView } from "@/components/fixture-view";
import { buildSections } from "@/lib/render-tree";
import type { Bundle } from "@/lib/types";

/**
 * The fixture page renders shared fixture data at build time; it never calls
 * the API. The bundle lives at the repository root so that both runtimes
 * validate byte-identical JSON.
 */
function loadFixture(): Bundle {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "..",
    "tests",
    "fixtures",
    "valid",
    "observatory.json",
  );
  return JSON.parse(readFileSync(fixturePath, "utf8")) as Bundle;
}

export default function FixturePage() {
  const sections = buildSections(loadFixture());
  return <FixtureView sections={sections} />;
}
