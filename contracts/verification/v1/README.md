# Claim verification transport v1

The Phase 05 contract for `POST /v1/verify`. It is separate from the bundle
contract at [`contracts/v1`](../../v1/bundle.schema.json); every successful
claim and passage pair is also validated through that contract before it is
returned. Shapes are in [`transport.schema.json`](transport.schema.json).

The endpoint is disabled unless a local operator enables it and an adoption
record names a checkpoint that passed the held-out criteria. See
[`docs/citation-verifier.md`](../../../docs/citation-verifier.md).

## Request

```json
{"schema_version": "1", "claims": [{"claim_id": "c1", "text": "...", "passage_id": "..."}]}
```

One to five claims with unique `claim_id` values (1-64 code points). `text` is
one atomic claim of 1-500 code points after trimming. Each claim names exactly
one passage in the active index. Clients cannot send source text; unknown
fields are rejected. The body is limited to 16 KiB.

## Response

Each result carries the claim ID, passage ID, offsets, source-span digest,
model version, policy version, `decision`, `reason` and, when the model produced
a usable output, a v1 `verdict`.

| decision | reason | verdict |
| --- | --- | --- |
| `approved` | `supported_at_threshold` | `supported` |
| `withheld` | `contradicted` | `contradicted` |
| `withheld` | `insufficient_evidence` | `insufficient` |
| `withheld` | `below_support_threshold`, `support_gate_disabled` | `supported` |
| `withheld` | `overlength_evidence` | `null` |
| `unavailable` | `invalid_model_output`, `no_model_output`, `verdict_failed_contract` | `null` |

`score` is the calibrated probability of the returned label. It is not the
probability that a claim is true. "Supported" means supported by that passage
only.

## Errors

| status | code |
| --- | --- |
| 422 | `E_VERIFY_REQUEST` |
| 404 | `E_EVIDENCE_UNKNOWN` |
| 409 | `E_EVIDENCE_CORRUPT` |
| 503 | `E_VERIFIER_UNAVAILABLE`, `E_RETRIEVAL_UNAVAILABLE` |
| 504 | `E_VERIFIER_DEADLINE` |

An error response never contains a verdict or the submitted text.

## Golden examples

The files in [`examples`](examples) are synthetic and were produced with a
test-only model. They show shape and wording, not real verification results.
The Python and web test suites both read them.
