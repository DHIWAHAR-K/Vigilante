import { describe, expect, it } from "vitest";

import { codePointLength, sliceByCodePoints } from "../spans";

describe("code-point span slicing", () => {
  it("slices simple ASCII text", () => {
    expect(sliceByCodePoints("Orbit launched in 2024.", 18, 22)).toBe("2024");
  });

  it("differs from UTF-16 substring when a non-BMP character precedes the span", () => {
    const text = "The rocket 🚀 lifted off in 2025.";
    expect(codePointLength(text)).toBe(32);
    expect(text.length).toBe(33); // UTF-16 code units
    expect(sliceByCodePoints(text, 27, 31)).toBe("2025");
    // A naive substring would be off by one and must never be used.
    expect(text.substring(27, 31)).not.toBe("2025");
  });

  it("handles astral characters inside the span", () => {
    expect(sliceByCodePoints("a𐍈bc", 1, 2)).toBe("𐍈");
  });
});
