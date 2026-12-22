# Conversation transport v1

This directory holds the Phase 06 conversational transport contract. It is
separate from the draft retrieval transport in
[`contracts/retrieval/v1`](../../retrieval/v1) and the claim verification
contract in [`contracts/verification/v1`](../../verification/v1). The
extractive `/v1/ask` surface is unchanged; conversation mode is separately
disabled by default and never a global default switch.

## Endpoint

- `POST /v1/conversation/turn` accepts exactly
  `{"schema_version": "1", "session_id": "...", "reset": false, "question": "..."}`
  as JSON. `session_id` and `reset` are optional; `reset` requires a
  `session_id`. The question is trimmed and must be 1-500 Unicode code points
  after trimming. `session_id` is opaque, server-issued, at most 64
  characters, per-tab and short-lived; unknown or expired sessions are
  refused.

The response is UTF-8 NDJSON. Every event carries `request_id`, `session_id`,
`turn_id`, an increasing `seq` starting at 0, and a `type`. The four event
types are:

- `started`: `seq` 0, with the corpus identity and the model identity
  (generator version, policy version, threshold, selection). A display needs
  the current request, session and turn identities plus the model and policy
  identities before it may show anything.
- `progress`: metadata only. `stage` is one of `retrieving`, `drafting`,
  `verifying`, with a small `detail` object of counts. No draft, claim or
  question text ever appears in a progress event.
- `result`: the single atomic terminal event. It contains only approved
  claims, numbered citations, withheld counts and the draft claim count.
  Withheld claims appear as counts by reason, never as text.
- `error`: the other terminal event, with a stable code and a safe message
  that never echoes question or claim text.

## Result semantics

- `answered`: `answer_claims` lists only claims that passed the adopted
  evidence aggregation policy. Each carries its `claim_id`, `text`,
  `citation` number and calibrated `score`. `citations` maps numbers to
  current passages of the active index (full passage ID, title, source URL,
  code point offsets, retrieval score).
- `abstained`: no claim qualified. `reason` is `no_lexical_evidence` (retrieval
  found nothing) or `no_supported_claims` (claims existed but none passed).
  `withheld_counts` says why, by reason: `contradicted_veto`,
  `insufficient_evidence`, `below_support_threshold`, `composite_claim`,
  `overlength_evidence`, `no_model_output` or `unavailable`.
- `clarification_requested`: a pronoun could not be resolved from the session
  and the turn asks for a subject instead of guessing.

## Status codes before streaming

- `422`: malformed body, unsupported version, bad question or session shape.
- `503`: conversation mode is disabled, no adopted aggregation policy is
  active, or retrieval is unavailable.

## Golden examples

[`examples/answered.ndjson`](examples/answered.ndjson),
[`examples/abstained.ndjson`](examples/abstained.ndjson),
[`examples/clarify.ndjson`](examples/clarify.ndjson) and
[`examples/error.ndjson`](examples/error.ndjson) are synthetic stream
examples consumed by the web test suite. They are examples of shape and
wording, not benchmark results, and their passages use `example.invalid`
sources.

## Identity and safety rules

- Handles (`h1`..`h5`) are stable within one turn only and map server-side to
  current passages; unknown or stale handles are refused.
- Retrieval runs afresh on every answerable turn. A prior turn's citations are
  never inherited, and citation inspection goes through `GET /v1/evidence`
  with the current passage ID.
- Generated URLs, offsets, verdicts or hidden instructions never reach the
  draft; composite claims are withheld, not shown.
- Nothing is kept on client disconnect; a superseded request's events are
  ignored by identity, not by arrival order.
