/**
 * Strict client-side parsing for the conversation transport.
 *
 * Stream reads decode UTF-8 incrementally, buffer partial lines and validate
 * event order: one started event, any number of progress events and exactly
 * one terminal result or error. Identities (request, session, turn) must
 * match across events and the sequence must strictly increase. A dropped or
 * premature stream never yields a partial answer, and progress events may
 * never carry claim text.
 */

import type {
  ConversationCitation,
  ConversationEvent,
  ConversationModel,
  ConversationProgressEvent,
  ConversationResult,
  ConversationStartedEvent,
  ConversationTerminal,
  ParsedConversationStream,
  ProgressStage,
} from "./conversation-types.ts";

export type ConversationTransportErrorKind = "malformed" | "incomplete";

export class ConversationTransportError extends Error {
  readonly kind: ConversationTransportErrorKind;

  constructor(kind: ConversationTransportErrorKind, message: string) {
    super(message);
    this.name = "ConversationTransportError";
    this.kind = kind;
  }
}

type JsonObject = Record<string, unknown>;

const PROGRESS_STAGES: ProgressStage[] = ["retrieving", "drafting", "verifying"];

function asObject(value: unknown, message: string): JsonObject {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new ConversationTransportError("malformed", message);
  }
  return value as JsonObject;
}

function asString(value: unknown, message: string): string {
  if (typeof value !== "string") {
    throw new ConversationTransportError("malformed", message);
  }
  return value;
}

function asInteger(value: unknown, message: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new ConversationTransportError("malformed", message);
  }
  return value;
}

function asNumber(value: unknown, message: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ConversationTransportError("malformed", message);
  }
  return value;
}

function parseModel(value: unknown): ConversationModel {
  const model = asObject(value, "The model identity was missing or malformed.");
  const selection = asObject(model.selection, "The policy selection was malformed.");
  return {
    generatorVersion: asString(model.generator_version, "The generator version was missing."),
    policyVersion: asString(model.policy_version, "The policy version was missing."),
    threshold:
      model.threshold === null
        ? null
        : asNumber(model.threshold, "The policy threshold was invalid."),
    selection: {
      alignmentVersion: asString(selection.alignment_version, "The alignment version was missing."),
      maxWindowSentences: asInteger(
        selection.max_window_sentences,
        "The window sentence limit was invalid.",
      ),
      maxWindowCodePoints: asInteger(
        selection.max_window_code_points,
        "The window code point limit was invalid.",
      ),
      maxCandidates: asInteger(selection.max_candidates, "The candidate limit was invalid."),
    },
  };
}

function parseCitation(value: unknown): ConversationCitation {
  const citation = asObject(value, "A citation was not an object.");
  return {
    number: asInteger(citation.number, "A citation number was invalid."),
    passageId: asString(citation.passage_id, "A citation passage ID was missing."),
    title: asString(citation.title, "A citation title was missing."),
    sourceUrl: asString(citation.source_url, "A citation source URL was missing."),
    start: asInteger(citation.start, "A citation start offset was invalid."),
    end: asInteger(citation.end, "A citation end offset was invalid."),
    score: asNumber(citation.score, "A citation score was invalid."),
  };
}

function parseResult(value: unknown): ConversationResult {
  const result = asObject(value, "The result was not an object.");
  const status = asString(result.status, "The result status was missing.");
  if (status !== "answered" && status !== "abstained" && status !== "clarification_requested") {
    throw new ConversationTransportError("malformed", "The result status was not recognized.");
  }
  if (!Array.isArray(result.answer_claims)) {
    throw new ConversationTransportError("malformed", "The answer claims were missing.");
  }
  if (!Array.isArray(result.citations)) {
    throw new ConversationTransportError("malformed", "The result citations were missing.");
  }
  const withheld = asObject(result.withheld_counts, "The withheld counts were malformed.");
  const withheldCounts: Record<string, number> = {};
  for (const [key, count] of Object.entries(withheld)) {
    withheldCounts[key] = asInteger(count, "A withheld count was invalid.");
  }
  if (status !== "answered" && result.answer_claims.length > 0) {
    throw new ConversationTransportError("malformed", "Only answered results carry claims.");
  }
  return {
    status,
    reason: typeof result.reason === "string" ? result.reason : undefined,
    message: typeof result.message === "string" ? result.message : undefined,
    answerClaims: result.answer_claims.map((claim) => {
      const object = asObject(claim, "An answer claim was not an object.");
      return {
        claimId: asString(object.claim_id, "An answer claim ID was missing."),
        text: asString(object.text, "An answer claim text was missing."),
        citation: asInteger(object.citation, "An answer claim citation was invalid."),
        score: asNumber(object.score, "An answer claim score was invalid."),
      };
    }),
    citations: result.citations.map(parseCitation),
    draftClaimCount: asInteger(result.draft_claim_count, "The draft claim count was invalid."),
    withheldCounts,
  };
}

function parseEvent(value: unknown): ConversationEvent {
  const event = asObject(value, "An event was not an object.");
  const requestId = asString(event.request_id, "An event request ID was missing.");
  const sessionId = asString(event.session_id, "An event session ID was missing.");
  const turnId = asString(event.turn_id, "An event turn ID was missing.");
  const seq = asInteger(event.seq, "An event sequence number was invalid.");
  const type = asString(event.type, "An event type was missing.");
  if (type === "started") {
    if (seq !== 0) {
      throw new ConversationTransportError("malformed", "The started event began past zero.");
    }
    const corpus = asObject(event.corpus, "The corpus identity was malformed.");
    return {
      requestId,
      sessionId,
      turnId,
      seq,
      type,
      corpus: {
        name: asString(corpus.name, "The corpus name was missing."),
        manifestDigest: asString(corpus.manifest_digest, "The corpus digest was missing."),
        sourceCount: asInteger(corpus.source_count, "The corpus source count was invalid."),
        passageCount: asInteger(corpus.passage_count, "The corpus passage count was invalid."),
      },
      model: parseModel(event.model),
    } satisfies ConversationStartedEvent;
  }
  if (type === "progress") {
    const stage = asString(event.stage, "A progress stage was missing.");
    if (!PROGRESS_STAGES.includes(stage as ProgressStage)) {
      throw new ConversationTransportError("malformed", "A progress stage was not recognized.");
    }
    const detail = asObject(event.detail, "A progress detail was malformed.");
    const counts: Record<string, number> = {};
    for (const [key, count] of Object.entries(detail)) {
      counts[key] = asInteger(count, "A progress count was invalid.");
    }
    return {
      requestId,
      sessionId,
      turnId,
      seq,
      type,
      stage: stage as ProgressStage,
      detail: counts,
    } satisfies ConversationProgressEvent;
  }
  if (type === "result") {
    return { requestId, sessionId, turnId, seq, type, result: parseResult(event.result) };
  }
  if (type === "error") {
    const error = asObject(event.error, "The error object was missing.");
    return {
      requestId,
      sessionId,
      turnId,
      seq,
      type,
      error: {
        code: asString(error.code, "The error code was missing."),
        message: asString(error.message, "The error message was missing."),
      },
    };
  }
  throw new ConversationTransportError("malformed", "The event type was not recognized.");
}

function parseEventLine(line: string): ConversationEvent {
  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    throw new ConversationTransportError("malformed", "The stream contained an unreadable event.");
  }
  return parseEvent(value);
}

/**
 * Read a complete conversation NDJSON stream from fetch.
 *
 * The optional callback fires for each accepted progress event so the UI can
 * show stage metadata while the turn runs. A terminal result is returned
 * only after the whole stream validates.
 */
export async function readConversationStream(
  stream: ReadableStream<Uint8Array>,
  onProgress?: (event: ConversationProgressEvent) => void,
): Promise<ParsedConversationStream> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let buffer = "";
  let started: ConversationStartedEvent | null = null;
  let terminal: ConversationTerminal | null = null;
  const progress: ConversationProgressEvent[] = [];

  const acceptLine = (line: string): void => {
    if (line.length === 0) {
      throw new ConversationTransportError("malformed", "The stream contained an empty event.");
    }
    const event = parseEventLine(line);
    if (started === null) {
      if (event.type !== "started") {
        throw new ConversationTransportError(
          "malformed",
          "The stream did not start with a started event.",
        );
      }
      started = event;
      return;
    }
    if (terminal !== null) {
      throw new ConversationTransportError(
        "malformed",
        "The stream contained more than one terminal event.",
      );
    }
    if (
      event.requestId !== started.requestId ||
      event.sessionId !== started.sessionId ||
      event.turnId !== started.turnId
    ) {
      throw new ConversationTransportError("malformed", "The stream mixed event identities.");
    }
    const lastSeq = progress.length > 0 ? (progress.at(-1)?.seq ?? started.seq) : started.seq;
    if (event.seq <= lastSeq) {
      throw new ConversationTransportError("malformed", "The event sequence did not increase.");
    }
    if (event.type === "progress") {
      progress.push(event);
      onProgress?.(event);
      return;
    }
    if (event.type === "result" || event.type === "error") {
      terminal = event;
      return;
    }
    throw new ConversationTransportError("malformed", "The stream repeated its started event.");
  };

  const drain = (): void => {
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      let line = buffer.slice(0, newline);
      buffer = buffer.slice(newline + 1);
      if (line.endsWith("\r")) {
        line = line.slice(0, -1);
      }
      acceptLine(line);
      newline = buffer.indexOf("\n");
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value !== undefined) {
        buffer += decoder.decode(value, { stream: true });
        drain();
      }
    }
    buffer += decoder.decode();
    drain();
  } catch (error) {
    if (error instanceof ConversationTransportError) {
      throw error;
    }
    throw new ConversationTransportError("incomplete", "The stream was interrupted mid-turn.");
  } finally {
    reader.releaseLock();
  }

  if (buffer.length > 0) {
    throw new ConversationTransportError("incomplete", "The stream ended mid-event.");
  }
  if (started === null || terminal === null) {
    throw new ConversationTransportError("incomplete", "The stream ended before a terminal event.");
  }
  return { started, progress, terminal };
}

/** Parse a whole NDJSON string; used by tests and the synthetic fixture. */
export function parseConversationNdjson(text: string): ParsedConversationStream {
  const lines = text.split("\n").filter((line) => line.length > 0);
  const sink: ConversationProgressEvent[] = [];
  const events = lines.map((line) => parseEventLine(line));
  const started = events[0];
  if (started === undefined || started.type !== "started") {
    throw new ConversationTransportError("malformed", "The stream did not start with started.");
  }
  const terminalCandidate = events[events.length - 1];
  if (terminalCandidate === undefined) {
    throw new ConversationTransportError("incomplete", "The stream was empty.");
  }
  if (terminalCandidate.type !== "result" && terminalCandidate.type !== "error") {
    throw new ConversationTransportError("malformed", "The last event was not terminal.");
  }
  for (const event of events.slice(1, -1)) {
    if (event.type !== "progress") {
      throw new ConversationTransportError("malformed", "Only progress events run mid-stream.");
    }
    if (
      event.requestId !== started.requestId ||
      event.sessionId !== started.sessionId ||
      event.turnId !== started.turnId
    ) {
      throw new ConversationTransportError("malformed", "The stream mixed event identities.");
    }
    sink.push(event);
  }
  return { started, progress: sink, terminal: terminalCandidate };
}
