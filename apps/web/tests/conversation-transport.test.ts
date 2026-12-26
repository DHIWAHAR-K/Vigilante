import { readFileSync } from "node:fs";
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  ConversationTransportError,
  parseConversationNdjson,
  readConversationStream,
} from "../src/lib/conversation-transport.ts";

const examples = new URL("../../../contracts/conversation/v1/examples/", import.meta.url);
const answeredText = readFileSync(new URL("answered.ndjson", examples), "utf8");
const abstainedText = readFileSync(new URL("abstained.ndjson", examples), "utf8");
const clarifyText = readFileSync(new URL("clarify.ndjson", examples), "utf8");
const errorText = readFileSync(new URL("error.ndjson", examples), "utf8");

function streamText(text: string): ReadableStream<Uint8Array> {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(bytes);
      controller.close();
    },
  });
}

test("answered conversation example parses with identity and progress", async () => {
  const parsed = await readConversationStream(streamText(answeredText));
  assert.equal(parsed.started.corpus.name, "vigilante-synthetic-retrieval-v2");
  assert.equal(parsed.started.model.policyVersion, "conversation-policy-1");
  assert.equal(parsed.started.model.threshold, 0.52);
  assert.deepEqual(
    parsed.progress.map((event) => event.stage),
    ["retrieving", "drafting", "verifying"],
  );
  if (parsed.terminal.type !== "result") {
    throw new Error("expected a result terminal event");
  }
  const result = parsed.terminal.result;
  assert.equal(result.status, "answered");
  assert.equal(result.answerClaims.length, 2);
  assert.equal(
    result.answerClaims[0]?.text,
    "Starlight Hill Observatory opened in 1998 after a decade of planning.",
  );
  assert.equal(result.answerClaims[0]?.citation, 1);
  assert.equal(result.citations[0]?.passageId.endsWith("syn-observatory-history:0:69"), true);
  assert.equal(result.draftClaimCount, 3);
  assert.deepEqual(result.withheldCounts, { composite_claim: 1 });
});

test("abstained conversation example carries withheld counts only", async () => {
  const parsed = await readConversationStream(streamText(abstainedText));
  if (parsed.terminal.type !== "result") {
    throw new Error("expected a result terminal event");
  }
  const result = parsed.terminal.result;
  assert.equal(result.status, "abstained");
  assert.equal(result.reason, "no_supported_claims");
  assert.equal(result.answerClaims.length, 0);
  assert.deepEqual(result.withheldCounts, {
    contradicted_veto: 1,
    insufficient_evidence: 2,
  });
});

test("clarification example asks instead of guessing", async () => {
  const parsed = await readConversationStream(streamText(clarifyText));
  if (parsed.terminal.type !== "result") {
    throw new Error("expected a result terminal event");
  }
  assert.equal(parsed.terminal.result.status, "clarification_requested");
  assert.equal(parsed.progress.length, 0);
});

test("error example is terminal and never echoes text", async () => {
  const parsed = await readConversationStream(streamText(errorText));
  assert.equal(parsed.terminal.type, "error");
  assert.equal(parsed.terminal.error.code, "E_GENERATION_FAILED");
});

test("a stream that mixes identities is refused", async () => {
  const answeredLines = answeredText.trim().split("\n");
  const foreignLines = abstainedText.trim().split("\n");
  const mixed = [answeredLines[0]!, foreignLines[1]!].join("\n") + "\n";
  await assert.rejects(
    () => readConversationStream(streamText(mixed)),
    (error: unknown) => {
      assert.ok(error instanceof ConversationTransportError);
      assert.equal(error.kind, "malformed");
      return true;
    },
  );
});

test("a truncated stream is incomplete and keeps nothing", async () => {
  const lines = answeredText.trim().split("\n");
  const truncated = lines.slice(0, 3).join("\n") + "\n";
  await assert.rejects(
    () => readConversationStream(streamText(truncated)),
    (error: unknown) => {
      assert.ok(error instanceof ConversationTransportError);
      assert.equal(error.kind, "incomplete");
      return true;
    },
  );
});

test("a mid-stream result is refused", () => {
  const lines = answeredText.trim().split("\n");
  const reordered = [lines[0]!, lines[4]!, lines[1]!].join("\n") + "\n";
  assert.throws(() => parseConversationNdjson(reordered), ConversationTransportError);
});

test("progress events never contain claim text", async () => {
  const parsed = await readConversationStream(streamText(answeredText));
  for (const event of parsed.progress) {
    const serialized = JSON.stringify(event);
    assert.equal(serialized.includes("answer_claims"), false);
    assert.equal(serialized.includes("Starlight"), false);
  }
});
