import { test } from "node:test";
import assert from "node:assert/strict";

import { initialViewerState, reduceViewer, type ViewerState } from "../src/lib/viewer-state.ts";
import type {
  AbstainedResult,
  AnsweredResult,
  EvidenceRecord,
  TransportCitation,
  TransportCorpus,
} from "../src/lib/viewer-types.ts";

const corpus: TransportCorpus = {
  name: "test-corpus",
  manifestDigest: "a".repeat(64),
  sourceCount: 1,
  passageCount: 2,
};

const citationOne: TransportCitation = {
  passageId: "a".repeat(64) + ":source:0:8",
  title: "Test source",
  sourceUrl: "https://example.invalid/source",
  start: 0,
  end: 8,
  score: 1,
};

const citationTwo: TransportCitation = {
  passageId: "a".repeat(64) + ":source:20:28",
  title: "Test source",
  sourceUrl: "https://example.invalid/source",
  start: 20,
  end: 28,
  score: 0.5,
};

const answered: AnsweredResult = {
  status: "answered",
  mode: "extractive",
  answer: "Test answer.",
  answerSha256: "b".repeat(64),
  citations: [citationOne, citationTwo],
  rankerVersion: "bm25-1",
  note: "Unverified extract.",
};

const abstained: AbstainedResult = {
  status: "abstained",
  mode: "extractive",
  answer: null,
  citations: [],
  rankerVersion: "bm25-1",
  note: "Unverified extract.",
};

const record: EvidenceRecord = {
  passageId: citationOne.passageId,
  snapshotId: "a".repeat(64),
  sourceId: "source",
  title: citationOne.title,
  sourceUrl: citationOne.sourceUrl,
  start: citationOne.start,
  end: citationOne.end,
  text: "Test",
  textSha256: "c".repeat(64),
  before: "",
  after: "",
};

function answeredState(): ViewerState {
  let state = reduceViewer(initialViewerState(), {
    type: "start-request",
    token: 1,
    question: "Test question?",
  });
  state = reduceViewer(state, { type: "receive-result", token: 1, corpus, result: answered });
  return state;
}

test("viewer lifecycle moves from question to selected evidence and back", () => {
  let state = reduceViewer(initialViewerState(), {
    type: "edit-question",
    question: "Test question?",
  });
  state = reduceViewer(state, { type: "start-request", token: 1, question: state.question });
  assert.equal(state.phase, "requesting");
  assert.equal(state.submittedQuestion, "Test question?");
  assert.equal(state.result, null);

  state = reduceViewer(state, { type: "receive-started", token: 1, corpus });
  assert.equal(state.corpus?.name, "test-corpus");

  state = reduceViewer(state, { type: "receive-result", token: 1, corpus, result: answered });
  assert.equal(state.phase, "answered");
  assert.equal(state.result, answered);

  state = reduceViewer(state, { type: "select-citation", index: 0, token: 1 });
  assert.equal(state.evidence.phase, "loading");
  assert.equal(state.evidence.citationIndex, 0);

  state = reduceViewer(state, { type: "evidence-ready", token: 1, record });
  assert.equal(state.evidence.phase, "ready");
  assert.equal(state.evidence.record, record);

  state = reduceViewer(state, { type: "select-citation", index: 1, token: 2 });
  assert.equal(state.evidence.phase, "loading");
  assert.equal(state.evidence.record, null);

  state = reduceViewer(state, { type: "close-evidence" });
  assert.equal(state.evidence.phase, "idle");
  assert.equal(state.evidence.citationIndex, null);
});

test("abstention has no answer, citations or evidence", () => {
  let state = reduceViewer(initialViewerState(), {
    type: "start-request",
    token: 1,
    question: "No match?",
  });
  state = reduceViewer(state, { type: "receive-result", token: 1, corpus, result: abstained });
  assert.equal(state.phase, "abstained");
  assert.equal(state.result?.answer, null);
  assert.deepEqual(state.result?.citations, []);
  assert.equal(state.evidence.phase, "idle");
});

test("superseded stream callbacks cannot replace a newer request", () => {
  let state = reduceViewer(initialViewerState(), {
    type: "start-request",
    token: 1,
    question: "First?",
  });
  state = reduceViewer(state, {
    type: "start-request",
    token: 2,
    question: "Second?",
  });
  state = reduceViewer(state, { type: "receive-started", token: 1, corpus });
  state = reduceViewer(state, { type: "receive-result", token: 1, corpus, result: answered });
  assert.equal(state.phase, "requesting");
  assert.equal(state.submittedQuestion, "Second?");
  assert.equal(state.result, null);

  state = reduceViewer(state, { type: "receive-started", token: 2, corpus });
  state = reduceViewer(state, { type: "receive-result", token: 2, corpus, result: answered });
  assert.equal(state.phase, "answered");
  assert.equal(state.submittedQuestion, "Second?");
});

test("late evidence results cannot replace a newer selection", () => {
  let state = answeredState();
  state = reduceViewer(state, { type: "select-citation", index: 0, token: 1 });
  state = reduceViewer(state, { type: "select-citation", index: 1, token: 2 });
  state = reduceViewer(state, { type: "evidence-ready", token: 1, record });
  assert.equal(state.evidence.phase, "loading");
  assert.equal(state.evidence.citationIndex, 1);

  state = reduceViewer(state, { type: "evidence-ready", token: 2, record });
  assert.equal(state.evidence.phase, "ready");
  assert.equal(state.evidence.citationIndex, 1);
});

test("interruption drops a partial result and failure can be retried", () => {
  let state = reduceViewer(initialViewerState(), {
    type: "start-request",
    token: 1,
    question: "Will retry?",
  });
  state = reduceViewer(state, {
    type: "interrupt",
    token: 1,
    message: "The response was interrupted.",
  });
  assert.equal(state.phase, "interrupted");
  assert.equal(state.result, null);
  assert.equal(state.submittedQuestion, "Will retry?");

  state = reduceViewer(state, {
    type: "start-request",
    token: 2,
    question: state.submittedQuestion ?? state.question,
  });
  assert.equal(state.phase, "requesting");
  assert.equal(state.result, null);
  assert.equal(state.question, "Will retry?");

  state = reduceViewer(state, {
    type: "fail",
    token: 2,
    message: "The service failed.",
  });
  assert.equal(state.phase, "failure");
  assert.equal(state.evidence.phase, "idle");
  assert.equal(state.submittedQuestion, "Will retry?");
});
