/**
 * Strict client-side parsing for the draft retrieval transport.
 *
 * Stream reads decode UTF-8 incrementally, buffer partial lines, validate event
 * order and require one terminal result or error. A dropped or premature
 * stream never yields a partial answer.
 */

import type {
  AnsweredResult,
  ErrorEvent,
  EvidenceRecord,
  ParsedStream,
  ResultEvent,
  StartedEvent,
  TransportCitation,
  TransportCorpus,
  TransportEvent,
  TransportResult,
} from "./viewer-types.ts";

export type TransportErrorKind = "malformed" | "incomplete";

export class TransportError extends Error {
  readonly kind: TransportErrorKind;

  constructor(kind: TransportErrorKind, message: string) {
    super(message);
    this.name = "TransportError";
    this.kind = kind;
  }
}

type JsonObject = Record<string, unknown>;

function asObject(value: unknown, message: string): JsonObject {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new TransportError("malformed", message);
  }
  return value as JsonObject;
}

function asString(value: unknown, message: string): string {
  if (typeof value !== "string") {
    throw new TransportError("malformed", message);
  }
  return value;
}

function asInteger(value: unknown, message: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TransportError("malformed", message);
  }
  return value;
}

function asNumber(value: unknown, message: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TransportError("malformed", message);
  }
  return value;
}

function parseCorpus(value: unknown): TransportCorpus {
  const corpus = asObject(value, "The response did not contain a valid corpus identity.");
  return {
    name: asString(corpus.name, "The corpus name was missing."),
    manifestDigest: asString(corpus.manifest_digest, "The corpus digest was missing."),
    sourceCount: asInteger(corpus.source_count, "The corpus source count was invalid."),
    passageCount: asInteger(corpus.passage_count, "The corpus passage count was invalid."),
  };
}

function parseCitation(value: unknown): TransportCitation {
  const citation = asObject(value, "A citation was not an object.");
  return {
    passageId: asString(citation.passage_id, "A citation passage ID was missing."),
    title: asString(citation.title, "A citation title was missing."),
    sourceUrl: asString(citation.source_url, "A citation source URL was missing."),
    start: asInteger(citation.start, "A citation start offset was invalid."),
    end: asInteger(citation.end, "A citation end offset was invalid."),
    score: asNumber(citation.score, "A citation score was invalid."),
  };
}

function parseResult(value: unknown): TransportResult {
  const result = asObject(value, "The result was not an object.");
  const status = asString(result.status, "The result status was missing.");
  if (result.mode !== "extractive") {
    throw new TransportError("malformed", "The result mode was not extractive.");
  }
  const rankerVersion = asString(result.ranker_version, "The ranker version was missing.");
  const note = asString(result.note, "The unverified notice was missing.");
  if (!Array.isArray(result.citations)) {
    throw new TransportError("malformed", "The result citations were missing.");
  }
  if (status === "abstained") {
    if (result.answer !== null) {
      throw new TransportError("malformed", "An abstained result contained an answer.");
    }
    if (result.citations.length !== 0) {
      throw new TransportError("malformed", "An abstained result contained citations.");
    }
    return {
      status: "abstained",
      mode: "extractive",
      answer: null,
      citations: [],
      rankerVersion,
      note,
    };
  }
  if (status !== "answered") {
    throw new TransportError("malformed", "The result status was not recognized.");
  }
  if (typeof result.answer !== "string" || result.answer.length === 0) {
    throw new TransportError("malformed", "An answered result was missing its answer.");
  }
  if (result.citations.length !== 1) {
    throw new TransportError("malformed", "An answered result must contain one citation.");
  }
  return {
    status: "answered",
    mode: "extractive",
    answer: result.answer,
    answerSha256: asString(result.answer_sha256, "The answer digest was missing."),
    citations: [parseCitation(result.citations[0])],
    rankerVersion,
    note,
  } satisfies AnsweredResult;
}

function parseEvent(value: unknown): TransportEvent {
  const event = asObject(value, "An event was not an object.");
  const requestId = asString(event.request_id, "An event request ID was missing.");
  const seq = asInteger(event.seq, "An event sequence number was invalid.");
  const type = asString(event.type, "An event type was missing.");
  if (type === "started") {
    if (seq !== 0) {
      throw new TransportError("malformed", "The started event did not begin at sequence zero.");
    }
    return { requestId, seq, type, corpus: parseCorpus(event.corpus) } satisfies StartedEvent;
  }
  if (type === "result") {
    if (seq < 1) {
      throw new TransportError("malformed", "The result sequence did not increase.");
    }
    return { requestId, seq, type, result: parseResult(event.result) } satisfies ResultEvent;
  }
  if (type === "error") {
    if (seq < 1) {
      throw new TransportError("malformed", "The error sequence did not increase.");
    }
    const error = asObject(event.error, "The error event was missing its error object.");
    return {
      requestId,
      seq,
      type,
      error: {
        code: asString(error.code, "The error code was missing."),
        message: asString(error.message, "The error message was missing."),
      },
    } satisfies ErrorEvent;
  }
  throw new TransportError("malformed", "The event type was not recognized.");
}

function parseEventLine(line: string): TransportEvent {
  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    throw new TransportError("malformed", "The response contained an unreadable event.");
  }
  return parseEvent(value);
}

/**
 * Read a complete NDJSON stream from fetch.
 *
 * The optional callback fires when the started event is accepted, so the UI can
 * show the active corpus while the answer is still being produced. A terminal
 * answer is returned only after the whole stream validates.
 */
export async function readNdjsonBody(
  stream: ReadableStream<Uint8Array>,
  onStarted?: (event: StartedEvent) => void,
): Promise<ParsedStream> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let buffer = "";
  let started: StartedEvent | null = null;
  let terminal: ResultEvent | ErrorEvent | null = null;

  const acceptLine = (line: string): void => {
    if (line.length === 0) {
      throw new TransportError("malformed", "The response contained an empty event.");
    }
    const event = parseEventLine(line);
    if (started === null) {
      if (event.type !== "started") {
        throw new TransportError("malformed", "The response did not start with a started event.");
      }
      started = event;
      onStarted?.(event);
      return;
    }
    if (terminal !== null) {
      throw new TransportError("malformed", "The response contained more than one terminal event.");
    }
    if (event.type === "started") {
      throw new TransportError("malformed", "The response contained more than one started event.");
    }
    if (event.requestId !== started.requestId) {
      throw new TransportError("malformed", "The response mixed request identities.");
    }
    if (event.seq <= started.seq) {
      throw new TransportError("malformed", "The terminal event did not increase the sequence.");
    }
    terminal = event;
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
    if (error instanceof TransportError) {
      throw error;
    }
    throw new TransportError("incomplete", "The response was interrupted before it completed.");
  } finally {
    reader.releaseLock();
  }

  if (buffer.length > 0) {
    throw new TransportError("incomplete", "The response ended in the middle of an event.");
  }
  if (started === null || terminal === null) {
    throw new TransportError("incomplete", "The response ended before a complete answer.");
  }
  return { started, terminal };
}

/** Validate the evidence endpoint payload before it reaches the UI. */
export function parseEvidencePayload(value: unknown): EvidenceRecord {
  const evidence = asObject(value, "The evidence response was not an object.");
  return {
    passageId: asString(evidence.passage_id, "The evidence passage ID was missing."),
    snapshotId: asString(evidence.snapshot_id, "The evidence snapshot ID was missing."),
    sourceId: asString(evidence.source_id, "The evidence source ID was missing."),
    title: asString(evidence.title, "The evidence title was missing."),
    sourceUrl: asString(evidence.source_url, "The evidence source URL was missing."),
    start: asInteger(evidence.start, "The evidence start offset was invalid."),
    end: asInteger(evidence.end, "The evidence end offset was invalid."),
    text: asString(evidence.text, "The evidence text was missing."),
    textSha256: asString(evidence.text_sha256, "The evidence digest was missing."),
    before: asString(evidence.before, "The evidence before-context was missing."),
    after: asString(evidence.after, "The evidence after-context was missing."),
  };
}
