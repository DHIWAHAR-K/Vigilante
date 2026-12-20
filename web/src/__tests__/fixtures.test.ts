/**
 * Contract v1 round-trip tests on the TypeScript side.
 * The same fixture file is validated and sliced in Python under api/tests,
 * so both languages must agree on every offset.
 */

import { describe, expect, it } from "vitest";

import rawBundle from "../../../tests/fixtures/v1/core.json";
import {
  BundleValidationError,
  displayVerdicts,
  extractCitedText,
  validateBundle,
} from "../contracts/validate";
import type { Citation, Claim, FixtureBundle, Passage } from "../contracts/v1";

const bundle = validateBundle(structuredClone(rawBundle));

function asRaw(value: unknown): Record<string, unknown> {
  return structuredClone(value) as Record<string, unknown>;
}

function claim(b: FixtureBundle, id: string): Claim {
  return b.claims.find((c) => c.id === id) as Claim;
}

function passage(b: FixtureBundle, id: string): Passage {
  return b.passages.find((p) => p.id === id) as Passage;
}

function citation(b: FixtureBundle, claimId: string): Citation {
  return claim(b, claimId).citations[0];
}

function citedText(b: FixtureBundle, claimId: string): string {
  const cit = citation(b, claimId);
  return extractCitedText(passage(b, cit.passage_id).text, cit);
}

function mutated(mutate: (copy: FixtureBundle) => void): FixtureBundle {
  const copy = structuredClone(rawBundle) as FixtureBundle;
  mutate(copy);
  return copy;
}

describe("fixture bundle round-trip", () => {
  it("validates against the schema and cross-record rules", () => {
    expect(bundle.schema_version).toBe("v1");
    expect(bundle.questions).toHaveLength(2);
    expect(bundle.claims).toHaveLength(4);
  });

  it("selects exactly '2024' for the supported claim", () => {
    expect(citedText(bundle, "c1")).toBe("2024");
  });

  it("selects '2025' after a non-BMP character using code points", () => {
    expect(citedText(bundle, "c4")).toBe("2025");
  });

  it("accepts the contradictory citation structurally but never marks it supported", () => {
    expect(citedText(bundle, "c2")).toBe("2024");
    expect(displayVerdicts(bundle)["c2"]).toBe("unverified");
    expect(bundle.expected["c2"]).toBe("contradicted");
  });

  it("keeps the missing-evidence claim citation-free", () => {
    expect(claim(bundle, "c3").citations).toHaveLength(0);
    expect(displayVerdicts(bundle)["c3"]).toBe("unverified");
    expect(bundle.expected["c3"]).toBe("insufficient_evidence");
  });

  it("has expected labels for every claim", () => {
    expect(Object.keys(bundle.expected).sort()).toEqual(bundle.claims.map((c) => c.id).sort());
  });
});

describe("negative contract cases", () => {
  it("rejects a citation pointing to a missing passage", () => {
    const bad = mutated((b) => {
      b.claims[0].citations[0].passage_id = "does-not-exist";
    });
    expect(() => validateBundle(bad)).toThrowError(BundleValidationError);
    expect(() => validateBundle(bad)).toThrowError(/dangling passage/);
  });

  it("rejects dangling question references", () => {
    expect(() =>
      validateBundle(
        mutated((b) => {
          b.claims[0].question_id = "does-not-exist";
        }),
      ),
    ).toThrowError(/dangling question/);
  });

  it("rejects duplicate passage IDs", () => {
    expect(() =>
      validateBundle(
        mutated((b) => {
          b.passages[1].id = "p1";
        }),
      ),
    ).toThrowError(/duplicate passage id/);
  });

  it("rejects out-of-range spans", () => {
    expect(() =>
      validateBundle(
        mutated((b) => {
          b.claims[0].citations[0].end = 99;
        }),
      ),
    ).toThrowError(/exceeds passage length/);
  });

  it("rejects empty or inverted spans", () => {
    expect(() =>
      validateBundle(
        mutated((b) => {
          b.claims[0].citations[0].start = 22;
        }),
      ),
    ).toThrowError(BundleValidationError);
  });

  it("rejects malformed schema versions", () => {
    const bad = asRaw(rawBundle);
    bad["schema_version"] = "v2";
    expect(() => validateBundle(bad)).toThrowError(/schema violation/);
  });

  it("rejects scored verdicts without a model version", () => {
    expect(() =>
      validateBundle(
        mutated((b) => {
          b.verdicts[0] = { claim_id: "c1", status: "supported", score: 0.9 };
        }),
      ),
    ).toThrowError(BundleValidationError);
  });

  it("accepts scored verdicts with a model version", () => {
    const scored = validateBundle(
      mutated((b) => {
        b.verdicts[0] = {
          claim_id: "c1",
          status: "supported",
          score: 0.9,
          model_version: "verifier-dev-0",
        };
      }),
    );
    expect(displayVerdicts(scored)["c1"]).toBe("supported");
  });

  it("rejects article offsets that do not match the passage text", () => {
    expect(() =>
      validateBundle(
        mutated((b) => {
          b.passages[0].article_end = 99;
        }),
      ),
    ).toThrowError(/article span length/);
  });
});
