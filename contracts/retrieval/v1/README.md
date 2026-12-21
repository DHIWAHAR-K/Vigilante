# Draft retrieval transport v1

This directory holds the Phase 03 draft transport contract for the interactive
evidence viewer. It is deliberately separate from the verified bundle contract
at [`contracts/v1/bundle.schema.json`](../../v1/bundle.schema.json). The
retrieval transport has no claims, no verdicts and no support label.

## Endpoints

- `POST /v1/ask` accepts exactly `{"question": "..."}` as JSON. The question is
  trimmed and must be 1-500 Unicode code points after trimming. The response is
  UTF-8 NDJSON with one `started` event, then exactly one `result` or `error`
  event.
- `GET /v1/evidence?passage_id=...` returns one evidence object for a passage
  in the active index.

NDJSON lines use camel-free snake_case to match the Python transport and the
existing retrieval records. Each event carries an opaque `request_id`, an
increasing `seq` starting at 0, and a `type`.

## Result semantics

An answered result contains the unchanged Phase 02 extractive answer, its
SHA-256 digest, the ranker version and the unverified note. It contains exactly
one citation: the top-ranked passage, with its full passage ID, source title,
HTTP(S) URL, code point offsets and retrieval score. The citation is not a
verdict and the score is not a confidence label.

An abstained result has `answer: null` and no citations. It means no lexical
match produced a positive hit; it is not an outage and must not be rendered as
a generated summary.

A terminal `error` event is used after streaming has begun. Request validation
and unavailable-index failures happen before streaming and use a JSON error
body with a stable code and a safe message.

## Evidence semantics

The evidence endpoint resolves one passage through `show`, verifies its
offsets and digest against the canonical source, and returns bounded context
of at most 200 code points before and after the exact span. It never returns a
whole source object, a filesystem path or a traceback.

Status codes:

- `422`: malformed, missing, repeated or extra query input.
- `404`: well-formed passage ID not present in the active index.
- `409`: the indexed evidence no longer verifies against the canonical source.
- `503`: retrieval is unavailable because no index is configured or it is
  missing, stale or malformed.

## Golden examples

[`examples/answered.ndjson`](examples/answered.ndjson),
[`examples/abstained.ndjson`](examples/abstained.ndjson) and
[`examples/error.ndjson`](examples/error.ndjson) are synthetic stream examples.
[`examples/evidence.json`](examples/evidence.json) is a synthetic evidence
record. The Python and web test suites both consume them. They are examples of
shape and wording, not benchmark results or verified claims.

## Limitations

The transport is a draft. It exposes one extractive answer and one top citation
per request. It does not stream model tokens, does not add a verifier, does not
promote lower-ranked hits, and does not establish factual support. The viewer
may show "Exact text match" only for a reconciled passage; that label is not a
claim-verification verdict.
