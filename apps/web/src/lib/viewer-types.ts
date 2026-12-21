/**
 * Draft retrieval transport types used by the evidence viewer.
 *
 * The wire format is snake_case in contracts/retrieval/v1. The viewer maps it
 * to camelCase at the parsing boundary so components never depend on raw
 * transport field names.
 */

export interface TransportCorpus {
  name: string;
  manifestDigest: string;
  sourceCount: number;
  passageCount: number;
}

export interface TransportCitation {
  passageId: string;
  title: string;
  sourceUrl: string;
  start: number;
  end: number;
  score: number;
}

export interface AnsweredResult {
  status: "answered";
  mode: "extractive";
  answer: string;
  answerSha256: string;
  citations: TransportCitation[];
  rankerVersion: string;
  note: string;
}

export interface AbstainedResult {
  status: "abstained";
  mode: "extractive";
  answer: null;
  citations: [];
  rankerVersion: string;
  note: string;
}

export type TransportResult = AnsweredResult | AbstainedResult;

export interface StartedEvent {
  requestId: string;
  seq: number;
  type: "started";
  corpus: TransportCorpus;
}

export interface ResultEvent {
  requestId: string;
  seq: number;
  type: "result";
  result: TransportResult;
}

export interface ErrorEvent {
  requestId: string;
  seq: number;
  type: "error";
  error: {
    code: string;
    message: string;
  };
}

export type TransportEvent = StartedEvent | ResultEvent | ErrorEvent;

export interface EvidenceRecord {
  passageId: string;
  snapshotId: string;
  sourceId: string;
  title: string;
  sourceUrl: string;
  start: number;
  end: number;
  text: string;
  textSha256: string;
  before: string;
  after: string;
}

export interface ParsedStream {
  started: StartedEvent;
  terminal: ResultEvent | ErrorEvent;
}
