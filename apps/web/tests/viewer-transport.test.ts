import { readFileSync } from "node:fs";
import { test } from "node:test";
import assert from "node:assert/strict";

import { parseEvidencePayload, readNdjsonBody, TransportError } from "../src/lib/viewer-ndjson.ts";
import { sha256Hex, verifyEvidence } from "../src/lib/viewer-evidence.ts";
import { safeHttpUrl } from "../src/lib/viewer-url.ts";

const examples = new URL("../../../contracts/retrieval/v1/examples/", import.meta.url);
const answeredText = readFileSync(new URL("answered.ndjson", examples), "utf8");
const abstainedText = readFileSync(new URL("abstained.ndjson", examples), "utf8");
const errorText = readFileSync(new URL("error.ndjson", examples), "utf8");
const evidenceText = readFileSync(new URL("evidence.json", examples), "utf8");

function streamText(text: string): ReadableStream<Uint8Array> {
  return streamBytes([...new TextEncoder().encode(text)].map((byte) => new Uint8Array([byte])));
}

function streamBytes(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(chunk);
      }
      controller.close();
    },
  });
}

test("shared answered example parses and reconciles its exact evidence", async () => {
  const parsed = await readNdjsonBody(streamText(answeredText));
  assert.equal(parsed.started.corpus.name, "vigilante-synthetic-retrieval-v2");
  if (parsed.terminal.type !== "result" || parsed.terminal.result.status !== "answered") {
    throw new Error("expected an answered shared example");
  }
  const result = parsed.terminal.result;
  const citation = result.citations[0];
  if (citation === undefined) {
    throw new Error("expected a citation in the shared answered example");
  }
  assert.equal(
    result.answer,
    "Starlight Hill Observatory opened in 1998 after a decade of planning.",
  );
  assert.equal(
    citation.passageId,
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:syn-observatory-history:0:69",
  );

  const evidence = parseEvidencePayload(JSON.parse(evidenceText));
  const verification = await verifyEvidence(citation, evidence, {
    text: result.answer,
    sha256: result.answerSha256,
  });
  assert.equal(verification.match, true);
  assert.equal(evidence.text, result.answer);
  assert.equal(evidence.before, "");
  assert.equal(evidence.after, " Its first public night followed in 1999.");
});

test("shared abstained and error examples preserve their terminal semantics", async () => {
  const abstained = await readNdjsonBody(streamText(abstainedText));
  if (abstained.terminal.type !== "result") {
    throw new Error("expected an abstained result");
  }
  assert.equal(abstained.terminal.result.status, "abstained");
  assert.equal(abstained.terminal.result.answer, null);
  assert.deepEqual(abstained.terminal.result.citations, []);

  const failed = await readNdjsonBody(streamText(errorText));
  if (failed.terminal.type !== "error") {
    throw new Error("expected an error result");
  }
  assert.equal(failed.terminal.error.code, "E_RETRIEVAL_FAILED");
});

test("UTF-8 is decoded correctly when a code point crosses byte chunks", async () => {
  const started = JSON.stringify({
    request_id: "unicode-request",
    seq: 0,
    type: "started",
    corpus: {
      name: "unicode-corpus",
      manifest_digest: "a".repeat(64),
      source_count: 1,
      passage_count: 1,
    },
  });
  const result = JSON.stringify({
    request_id: "unicode-request",
    seq: 1,
    type: "result",
    result: {
      status: "answered",
      mode: "extractive",
      answer: "🌠 café after the split",
      answer_sha256: "b".repeat(64),
      citations: [
        {
          passage_id: "a".repeat(64) + ":source:0:5",
          title: "Unicode source",
          source_url: "https://example.invalid/unicode",
          start: 0,
          end: 5,
          score: 1,
        },
      ],
      ranker_version: "bm25-1",
      note: "Unverified extract.",
    },
  });
  const text = `${started}\n${result}\n`;
  const bytes = new TextEncoder().encode(text);
  const parsed = await readNdjsonBody(
    streamBytes([...bytes].map((byte) => new Uint8Array([byte]))),
  );
  if (parsed.terminal.type !== "result" || parsed.terminal.result.status !== "answered") {
    throw new Error("expected an answered result");
  }
  assert.equal(parsed.terminal.result.answer, "🌠 café after the split");
});

test("a premature end before a terminal result is incomplete, not an answer", async () => {
  const started = answeredText.split("\n")[0];
  await assert.rejects(
    readNdjsonBody(streamText(`${started}\n`)),
    (error: unknown) => error instanceof TransportError && error.kind === "incomplete",
  );
  await assert.rejects(
    readNdjsonBody(streamText(`${started}\n{"request_id":"synthetic-request-1"`)),
    (error: unknown) => error instanceof TransportError && error.kind === "incomplete",
  );
});

test("malformed and out-of-order events are rejected", async () => {
  await assert.rejects(
    readNdjsonBody(streamText("not-json\n")),
    (error: unknown) => error instanceof TransportError && error.kind === "malformed",
  );

  const resultLine = answeredText.split("\n")[1];
  await assert.rejects(
    readNdjsonBody(streamText(`${resultLine}\n`)),
    (error: unknown) => error instanceof TransportError && error.kind === "malformed",
  );

  const startedLine = answeredText.split("\n")[0];
  await assert.rejects(
    readNdjsonBody(streamText(`${startedLine}\n${startedLine}\n`)),
    (error: unknown) => error instanceof TransportError && error.kind === "malformed",
  );
});

test("evidence verification rejects identity, offset, digest and expected-text mismatches", async () => {
  const parsed = await readNdjsonBody(streamText(answeredText));
  if (parsed.terminal.type !== "result" || parsed.terminal.result.status !== "answered") {
    throw new Error("expected an answered shared example");
  }
  const result = parsed.terminal.result;
  const citation = result.citations[0];
  if (citation === undefined) {
    throw new Error("expected a citation");
  }
  const evidence = parseEvidencePayload(JSON.parse(evidenceText));

  const wrongOffset = await verifyEvidence(citation, { ...evidence, start: 1 });
  assert.equal(wrongOffset.match, false);

  const wrongDigest = await verifyEvidence(citation, { ...evidence, textSha256: "0".repeat(64) });
  assert.equal(wrongDigest.match, false);

  const wrongExpectedText = await verifyEvidence(citation, evidence, {
    text: "A different answer.",
    sha256: result.answerSha256,
  });
  assert.equal(wrongExpectedText.match, false);
});

test("repeated text remains tied to the requested offsets", async () => {
  const text = "repeat";
  const digest = await sha256Hex(text);
  const citation = {
    passageId: "a".repeat(64) + ":source:10:16",
    title: "Repeated source",
    sourceUrl: "https://example.invalid/repeated",
    start: 10,
    end: 16,
    score: 1,
  };
  const evidence = {
    passageId: citation.passageId,
    snapshotId: "a".repeat(64),
    sourceId: "source",
    title: citation.title,
    sourceUrl: citation.sourceUrl,
    start: citation.start,
    end: citation.end,
    text,
    textSha256: digest,
    before: "",
    after: "",
  };
  const verification = await verifyEvidence(citation, evidence);
  assert.equal(verification.match, true);
});

test("identical shifted offsets with unchanged IDs are rejected", async () => {
  const text = "repeat";
  const digest = await sha256Hex(text);
  const citation = {
    passageId: "a".repeat(64) + ":source:10:16",
    title: "Repeated source",
    sourceUrl: "https://example.invalid/repeated",
    start: 12,
    end: 18,
    score: 1,
  };
  const evidence = {
    passageId: citation.passageId,
    snapshotId: "a".repeat(64),
    sourceId: "source",
    title: citation.title,
    sourceUrl: citation.sourceUrl,
    start: citation.start,
    end: citation.end,
    text,
    textSha256: digest,
    before: "",
    after: "",
  };
  const verification = await verifyEvidence(citation, evidence);
  assert.equal(verification.match, false);
});

test("correct digest is not enough when text length does not fill the span", async () => {
  const text = "abc";
  const digest = await sha256Hex(text);
  const citation = {
    passageId: "a".repeat(64) + ":source:0:4",
    title: "Short source",
    sourceUrl: "https://example.invalid/short",
    start: 0,
    end: 4,
    score: 1,
  };
  const evidence = {
    passageId: citation.passageId,
    snapshotId: "a".repeat(64),
    sourceId: "source",
    title: citation.title,
    sourceUrl: citation.sourceUrl,
    start: citation.start,
    end: citation.end,
    text,
    textSha256: digest,
    before: "",
    after: "",
  };
  const verification = await verifyEvidence(citation, evidence);
  assert.equal(verification.match, false);
});

test("non-BMP text is measured in Unicode code points", async () => {
  const text = "🌠abc";
  const digest = await sha256Hex(text);
  const citation = {
    passageId: "a".repeat(64) + ":source:0:4",
    title: "Unicode source",
    sourceUrl: "https://example.invalid/unicode",
    start: 0,
    end: 4,
    score: 1,
  };
  const evidence = {
    passageId: citation.passageId,
    snapshotId: "a".repeat(64),
    sourceId: "source",
    title: citation.title,
    sourceUrl: citation.sourceUrl,
    start: citation.start,
    end: citation.end,
    text,
    textSha256: digest,
    before: "",
    after: "",
  };
  const verification = await verifyEvidence(citation, evidence);
  assert.equal(verification.match, true);
});

test("only absolute HTTP(S) source links become anchors", () => {
  assert.equal(safeHttpUrl("https://example.invalid/source"), "https://example.invalid/source");
  assert.equal(safeHttpUrl("http://example.invalid/source"), "http://example.invalid/source");
  assert.equal(safeHttpUrl("javascript:alert(1)"), null);
  assert.equal(safeHttpUrl("/relative"), null);
  assert.equal(safeHttpUrl("not a url"), null);
});
