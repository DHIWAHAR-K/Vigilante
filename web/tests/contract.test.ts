import { readFileSync, readdirSync } from "node:fs";
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { sliceCodePoints, validateAnswer } from "../src/lib/contract";
const directory = fileURLToPath(
  new URL("../../tests/fixtures/", import.meta.url),
);
const read = (path: string): unknown =>
  JSON.parse(readFileSync(`${directory}/${path}`, "utf8"));
export const supported = () => validateAnswer(read("valid/supported.json"));
describe("shared fixtures", () => {
  for (const name of readdirSync(`${directory}/valid`).filter((name) =>
    name.endsWith(".json"),
  ))
    it(`accepts ${name} without modification`, () => {
      const value = read(`valid/${name}`);
      expect(validateAnswer(value)).toEqual(value);
    });
  for (const name of readdirSync(`${directory}/invalid`).filter((name) =>
    name.endsWith(".json"),
  ))
    it(`rejects ${name}`, () => {
      expect(() => validateAnswer(read(`invalid/${name}`))).toThrow();
    });
});
it("slices the literal span after emoji, preserving citation order and end boundary", () => {
  const answer = supported();
  expect(answer.claims[0].passage_ids).toEqual(["passage-2", "passage-1"]);
  expect(sliceCodePoints(answer.sources[0].text, 49, 68)).toBe(
    "The gate is closed.",
  );
  expect(sliceCodePoints(answer.sources[0].text, 31, 48)).toBe(
    "The dome is blue.",
  );
  expect(Array.from(answer.sources[0].text)).toHaveLength(68);
});
it("accepts an individual insufficient verdict independently of envelope outcome", () => {
  const answer = supported();
  answer.verdicts[0].label = "insufficient";
  answer.verdicts[0].evidence = null;
  expect(validateAnswer(answer).outcome).toBe("answered");
});
it.each([NaN, Infinity, -Infinity])(
  "rejects non-finite retrieval score %s",
  (number) => {
    const answer = supported();
    answer.passages[0].retrieval_score = number;
    expect(() => validateAnswer(answer)).toThrow();
  },
);
it.each(["\ud800", "\udfff"])(
  "rejects lone surrogates in any string",
  (surrogate) => {
    const answer = supported();
    answer.question.text += surrogate;
    expect(() => validateAnswer(answer)).toThrow();
  },
);
const whitespaceCodePoints = [
  0x0009, 0x000a, 0x000b, 0x000c, 0x000d, 0x001c, 0x001d, 0x001e, 0x001f,
  0x0020, 0x0085, 0x00a0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004,
  0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f,
  0x205f, 0x3000, 0xfeff,
];
it.each(whitespaceCodePoints)(
  "uses shared whitespace rules for U+%s without normalization",
  (codePoint) => {
    const whitespace = String.fromCodePoint(codePoint);
    const blankQuestion = supported();
    blankQuestion.question.text = whitespace;
    expect(() => validateAnswer(blankQuestion)).toThrow();
    const blankModel = supported();
    blankModel.verdicts[0].model_version = whitespace;
    expect(() => validateAnswer(blankModel)).toThrow();
    const nonblank = supported();
    nonblank.question.text = `${whitespace}e\u0301${whitespace}`;
    nonblank.verdicts[0].model_version = `${whitespace}fixture-v1${whitespace}`;
    const before = structuredClone(nonblank);
    expect(validateAnswer(nonblank)).toEqual(before);
  },
);
it("does not mistake zero-width space for contract whitespace", () => {
  const answer = supported();
  answer.question.text = "\u200b";
  answer.verdicts[0].model_version = "\u200b";
  expect(validateAnswer(answer)).toEqual(answer);
});
it.each([
  -Number.MAX_SAFE_INTEGER,
  Number.MAX_SAFE_INTEGER,
  -Number.MAX_SAFE_INTEGER - 1,
  Number.MAX_SAFE_INTEGER + 1,
  -Number.MAX_VALUE,
  Number.MAX_VALUE,
])("accepts finite retrieval score %s", (score) => {
  const answer = supported();
  answer.passages[0].retrieval_score = score;
  expect(validateAnswer(answer)).toEqual(answer);
});

it("accepts mathematically integral JSON offsets without changing values", () => {
  const encoded = JSON.stringify(supported()).replace(
    '"start":31',
    '"start":31.0',
  );
  const answer = JSON.parse(encoded);
  expect(validateAnswer(answer)).toEqual(supported());
});
it("does not coerce or fill fields", () => {
  const answer = supported();
  const input = { ...answer, schema_version: 1 };
  const before = structuredClone(input);
  expect(() => validateAnswer(input)).toThrow();
  expect(input).toEqual(before);
});
it("rejects a swapped verdict pair even when the passage exists", () => {
  const answer = supported();
  answer.verdicts[0].passage_id = "passage-1";
  expect(() => validateAnswer(answer)).toThrow();
});
it.each(["supported", "contradicted", "unchecked", "no-evidence"])(
  "JSON stdin/stdout helper preserves %s",
  (id) => {
    const input = read(`valid/${id}.json`);
    const output = execFileSync(
      process.execPath,
      ["--import", "tsx", "scripts/roundtrip.ts"],
      { input: JSON.stringify(input), encoding: "utf8" },
    );
    expect(JSON.parse(output)).toEqual(input);
  },
);
it.each([1, 2, 3])(
  "roundtrip helper preserves UTF-8 split after emoji byte %s",
  async (emojiBytes) => {
    const input = supported();
    const bytes = Buffer.from(JSON.stringify(input), "utf8");
    const emojiStart = bytes.indexOf(Buffer.from("🔬", "utf8"));
    expect(emojiStart).toBeGreaterThan(-1);
    const split = emojiStart + emojiBytes;
    const child = spawn(process.execPath, [
      "--import",
      "tsx",
      "scripts/roundtrip.ts",
    ]);
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderr += chunk;
    });
    const closed = new Promise<number | null>((resolve, reject) => {
      child.once("error", reject);
      child.once("close", resolve);
    });
    try {
      child.stdin.write(bytes.subarray(0, split));
      // Let the helper consume an incomplete UTF-8 character before the next write.
      await delay(500);
      child.stdin.end(bytes.subarray(split));
      expect(await closed).toBe(0);
      expect(stderr).toBe("");
      expect(JSON.parse(stdout)).toEqual(input);
    } finally {
      if (child.exitCode === null) child.kill();
    }
  },
);
it("roundtrip helper rejects dangling citations without stdout or data leakage", () => {
  const result = spawnSync(
    process.execPath,
    ["--import", "tsx", "scripts/roundtrip.ts"],
    {
      input: JSON.stringify(read("invalid/missing-passage.json")),
      encoding: "utf8",
    },
  );
  expect(result.status).toBe(1);
  expect(result.stdout).toBe("");
  expect(result.stderr).toBe("Invalid answer contract\n");
});
