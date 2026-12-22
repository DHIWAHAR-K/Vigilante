"""Offline verifier tests: policy, data preparation, calibration, locks and API."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import verifierkit as kit
from jsonschema import Draft202012Validator

from app.verification import LABELS, VerificationError, artifacts, evaluation, prepare
from app.verification.calibration import (
    GateCriteria,
    fit_temperature,
    gate_counts,
    meets,
    negative_log_likelihood,
    select_threshold,
)
from app.verification.experiment import evaluate_models
from app.verification.metrics import evaluate, ratio
from app.verification.models import FakeModel
from app.verification.pairs import Pair, map_upstream_label, model_label_order
from app.verification.policy import Scored, decide, predicted, softmax
from app.verification.service import load_adopted
from app.verification.settings import REPO_ROOT
from app.verification.smoke import check_fixtures, run_smoke

CONTRACT = REPO_ROOT / "contracts" / "verification" / "v1"
YES, NO, UNKNOWN = kit.SUPPORTED_LOGITS, kit.CONTRADICTED_LOGITS, kit.INSUFFICIENT_LOGITS
CRITERIA = GateCriteria(0.05, 0.95, 30)


def _schema(name: str) -> Draft202012Validator:
    schema = json.loads((CONTRACT / "transport.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator({"$ref": f"#/$defs/{name}", "$defs": schema["$defs"]})


def test_fixture_suites_and_fake_end_to_end() -> None:
    assert check_fixtures() == {"probe_pairs": 18, "challenge_pairs": 63}
    assert run_smoke()["model"] == "fake-test-only"


def test_label_mappings_fail_closed() -> None:
    assert [map_upstream_label(v) for v in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")] == list(
        LABELS
    )
    for unknown in ("supports", "", None, 0):
        with pytest.raises(VerificationError):
            map_upstream_label(unknown)
    order = model_label_order({0: "contradiction", 1: "entailment", 2: "neutral"})
    assert order == ("contradicted", "supported", "insufficient")
    for broken in (
        {0: "entailment", 1: "neutral"},
        {0: "entailment", 1: "entailment", 2: "neutral"},
        {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
        {1: "contradiction", 2: "entailment", 3: "neutral"},
    ):
        with pytest.raises(VerificationError):
            model_label_order(broken)


def test_invalid_logits_and_ties_never_approve() -> None:
    for logits in ((math.nan, 0.0, 0.0), (math.inf, 0.0, 0.0), (1.0, 0.0)):
        with pytest.raises(VerificationError):
            softmax(logits)
        assert decide(Scored(logits), 1.0, 0.5).decision == "unavailable"
    assert predicted((0.4, 0.4, 0.2)) != "supported"
    assert decide(YES, 1.0, None).reason == "support_gate_disabled"
    assert decide(Scored((0.5, 0.0, 0.0)), 1.0, 0.9).reason == "below_support_threshold"
    assert decide(Scored(None, "overlength_evidence"), 1.0, 0.5).decision == "withheld"
    assert decide(YES, 1.0, 0.9).decision == "approved"


def test_calibration_math() -> None:
    # Two of three confident predictions are right, so the fit must soften them.
    rows = [(YES.logits or (), "supported")] * 2 + [(YES.logits or (), "insufficient")]
    temperature = fit_temperature(rows)
    assert temperature > 1
    assert negative_log_likelihood(rows, temperature) < negative_log_likelihood(rows, 1.0)
    assert softmax((6.0, 0.0, 0.0), temperature)[0] == pytest.approx(2 / 3, abs=1e-3)
    with pytest.raises(VerificationError):
        fit_temperature([])


def test_gate_selection_and_zero_approvals() -> None:
    weak = Scored((2.0, 0.0, 0.0))  # support probability about 0.787
    rows = [(YES, "supported")] * 30 + [(weak, "insufficient")] * 10 + [(NO, "contradicted")] * 10
    # Every threshold that drops the weak false positives is tied; take the highest.
    assert select_threshold(rows, 1.0, CRITERIA) == 0.99
    assert select_threshold(rows[:29], 1.0, CRITERIA) is None
    nothing = gate_counts([(NO, "supported"), (NO, "contradicted")], 1.0, 0.5)
    assert nothing["approvals"] == 0
    assert meets(nothing, CRITERIA) == ["min_approvals", "support_precision"]


def test_metric_denominators() -> None:
    assert ratio(0, 0)["value"] is None
    scored = [YES, YES, NO, Scored(None, "overlength_evidence"), Scored((math.nan, 0, 0))]
    gold = ["supported", "insufficient", "contradicted", "supported", "insufficient"]
    report = evaluate(scored[:4], gold[:4], list("abcd"), 1.0, 0.9)
    assert (report["coverage"]["count"], report["coverage"]["total"]) == (2, 4)
    assert (report["support_precision"]["count"], report["support_precision"]["total"]) == (1, 2)
    assert report["false_approval_rate"]["total"] == 2
    assert report["missed_support"] == ratio(1, 2)
    assert report["insufficient_false_approvals"]["count"] == 1
    assert report["contradiction_false_approvals"]["count"] == 0
    assert report["overlength"]["count"] == 1
    empty = evaluate([NO], ["contradicted"], ["a"], 1.0, 0.9)
    assert empty["support_precision"]["value"] is None


def _row(partition: str, number: int, **changes: str) -> prepare.Row:
    record = {
        "unique_id": f"{partition}-{number}",
        "case_id": f"{partition}-case-{number}",
        "page": f"Page {partition} {number}",
        "evidence": f"Evidence {partition} {number}.",
        "claim": f"Claim {partition} {number}.",
        "label": ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")[number % 3],
        **changes,
    }
    return prepare.parse_row(partition, record)


def test_splits_are_disjoint_and_leakage_is_quarantined() -> None:
    rows = [_row(p, n) for p in prepare.PARTITIONS for n in range(12)]
    rows += [
        _row("train", 100, page="Page test 1"),  # same article as a test row
        _row("train", 101, claim="claim  DEV 2.", evidence="evidence dev 2."),  # same pair
        _row("train", 102, page="Benchmark Article"),
    ]
    targets = {"train": 6, "selection": 3, "calibration": 3, "test": 6}
    splits, report = prepare.build_splits(rows, targets, 42, 20, {"benchmark article"}, set())
    groups = [{p.group for p in pairs} for pairs in splits.values()]
    assert sum(len(g) for g in groups) == len(set().union(*groups))
    ids = {p.pair_id for pairs in splits.values() for p in pairs}
    assert not ids & {"train-100", "test-1", "train-101", "dev-2", "train-102"}
    assert report["attrition"]["quarantined_cross_partition_groups"] == 2
    assert report["attrition"]["excluded_benchmark_article_rows"] == 1
    again, _ = prepare.build_splits(rows, targets, 42, 20, {"benchmark article"}, set())
    assert again == splits
    with pytest.raises(VerificationError, match="infeasible"):
        prepare.build_splits(rows, {**targets, "test": 500}, 42, 20, set(), set())
    with pytest.raises(VerificationError):
        _row("train", 1, page="")


def test_unapproved_artifacts_are_refused(tmp_path: Path) -> None:
    ledger = json.loads(artifacts.ARTIFACTS_PATH.read_text(encoding="utf-8"))
    for entry in ledger["artifacts"].values():
        entry["approved"] = False
    path = tmp_path / "artifacts.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    for name in ("nli_stock", "vitaminc"):
        with pytest.raises(VerificationError, match="not approved"):
            artifacts.approved_entry(name, path)


def test_manifest_identity_and_single_held_out_run(tmp_path: Path) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"one")
    manifest = tmp_path / "manifest.json"
    frozen = evaluation.build_manifest({"model": weights}, {"threshold": 0.9})
    manifest.write_text(json.dumps(frozen))
    assert evaluation.verify_manifest(manifest, frozen) == frozen
    weights.write_bytes(b"two")
    with pytest.raises(VerificationError, match="model"):
        evaluation.verify_manifest(
            manifest, evaluation.build_manifest({"model": weights}, {"threshold": 0.9})
        )
    evaluation.claim_held_out(tmp_path / "lock", manifest)
    with pytest.raises(VerificationError, match="already invoked"):
        evaluation.claim_held_out(tmp_path / "lock", manifest)


def test_adoption_needs_gate_and_wrong_date_cases() -> None:
    rows = [(YES, "supported")] * 30 + [(NO, "contradicted")] * 30
    assert evaluation.adoption_decision(rows, [("d1", NO)], 1.0, 0.9, CRITERIA)["adopted"]
    for mandatory, threshold, reason in (
        ([("d1", YES)], 0.9, "mandatory_wrong_date_approved"),
        ([], 0.9, "mandatory_wrong_date_cases_missing"),
        ([("d1", NO)], None, "no_feasible_calibration_threshold"),
    ):
        record = evaluation.adoption_decision(rows, mandatory, 1.0, threshold, CRITERIA)
        assert not record["adopted"] and reason in record["reasons"]


def test_held_out_requires_a_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}")
    monkeypatch.setattr("app.verification.experiment.CALIBRATION", calibration)
    with pytest.raises(VerificationError, match="--manifest"):
        evaluate_models("cpu", held_out=True, manifest=None)


def test_rejected_checkpoint_is_never_loaded(tmp_path: Path) -> None:
    record = tmp_path / "adoption.json"
    record.write_text(json.dumps({"adopted": False, "policy_version": "verification-policy-1"}))
    with pytest.raises(VerificationError, match="not adopted"):
        load_adopted(record)


def _request(passage_id: str, *texts: str) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "claims": [
            {"claim_id": f"c{number}", "text": text, "passage_id": passage_id}
            for number, text in enumerate(texts, 1)
        ],
    }


def test_mixed_draft_with_unicode_span(tmp_path: Path) -> None:
    manifest, index_path, index = kit.build(tmp_path)
    passage = kit.passage_id(index, "s-unicode")
    texts = ["Right claim.", "Wrong date.", "Omitted fact.", "Partial claim."]
    model = FakeModel(dict(zip(texts, (YES, NO, UNKNOWN, UNKNOWN), strict=True)))
    response = kit.client(manifest, index_path, model).post(
        "/v1/verify", json=_request(passage, *texts)
    )
    body = response.json()
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    _schema("response").validate(body)
    assert [r["decision"] for r in body["results"]] == ["approved", *["withheld"] * 3]
    assert [r["verdict"]["label"] for r in body["results"]] == [
        "supported",
        "contradicted",
        "insufficient",
        "insufficient",
    ]
    span = index.passages[passage]
    assert (body["results"][0]["start"], body["results"][0]["end"]) == (span["start"], span["end"])


@pytest.mark.parametrize(
    "payload",
    [
        b"not json",
        {"schema_version": "1", "claims": []},
        {"schema_version": "2", "claims": [{}]},
        {"source_text": "x"},
    ],
)
def test_malformed_requests(tmp_path: Path, payload: Any) -> None:
    manifest, index_path, _ = kit.build(tmp_path)
    client = kit.client(manifest, index_path, FakeModel({}))
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    assert client.post("/v1/verify", content=body).status_code == 422


def test_claim_rules(tmp_path: Path) -> None:
    manifest, index_path, index = kit.build(tmp_path)
    passage = kit.passage_id(index, "s-observatory")
    client = kit.client(manifest, index_path, FakeModel({"x" * 500: YES}))
    good = _request(passage, "  " + "x" * 500 + "  ")
    assert client.post("/v1/verify", json=good).json()["results"][0]["decision"] == "approved"
    duplicate = _request(passage, "a", "b")
    duplicate["claims"][1]["claim_id"] = "c1"
    extra = _request(passage, "a")
    extra["claims"][0]["source_text"] = "arbitrary"
    for bad in (
        _request(passage, " "),
        _request(passage, "x" * 501),
        _request(passage, *"abcdef"),
        _request("not-an-id", "a"),
        _request(passage, "a" * 20000),
        duplicate,
        extra,
    ):
        response = client.post("/v1/verify", json=bad)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "E_VERIFY_REQUEST"
    unknown = passage.rsplit(":", 1)[0] + ":9999"
    assert client.post("/v1/verify", json=_request(unknown, "a")).status_code == 404


def test_stale_source_is_an_integrity_error(tmp_path: Path) -> None:
    manifest, index_path, index = kit.build(tmp_path)
    passage = kit.passage_id(index, "s-observatory")
    client = kit.client(manifest, index_path, FakeModel({"a": YES}))
    snapshot = client.app.state.retrieval.snapshot  # type: ignore[attr-defined]
    snapshot.index.passages[passage]["text"] = "Changed after indexing."
    response = client.post("/v1/verify", json=_request(passage, "a"))
    assert response.status_code == 409
    assert "results" not in response.json()


def test_disabled_and_missing_index(tmp_path: Path) -> None:
    manifest, index_path, index = kit.build(tmp_path)
    payload = _request(kit.passage_id(index, "s-observatory"), "a secret claim")
    disabled = kit.client(manifest, index_path, None).post("/v1/verify", json=payload)
    assert disabled.status_code == 503
    assert disabled.json()["error"]["code"] == "E_VERIFIER_UNAVAILABLE"
    assert "secret" not in disabled.text
    missing = kit.client(manifest, tmp_path / "absent.json", FakeModel({}))
    assert missing.post("/v1/verify", json=payload).status_code == 503


class _Slow:
    version = "fake-slow"

    def __init__(self) -> None:
        self.release = threading.Event()

    def score(self, pairs: Sequence[Pair]) -> list[Scored]:
        self.release.wait(5)
        return [YES for _ in pairs]


def test_timeout_then_retry(tmp_path: Path) -> None:
    manifest, index_path, index = kit.build(tmp_path)
    payload = _request(kit.passage_id(index, "s-observatory"), "a")
    model = _Slow()
    with kit.client(manifest, index_path, model) as client:
        verifier = client.app.state.verifier  # type: ignore[attr-defined]
        verifier.deadline_seconds = 0.2
        late = client.post("/v1/verify", json=payload)
        assert late.status_code == 504 and "results" not in late.json()
        model.release.set()
        time.sleep(0.05)
        verifier.deadline_seconds = 5
        assert client.post("/v1/verify", json=payload).status_code == 200


def test_queue_is_bounded(tmp_path: Path) -> None:
    manifest, index_path, index = kit.build(tmp_path)
    payload = _request(kit.passage_id(index, "s-observatory"), "a")
    client = kit.client(manifest, index_path, FakeModel({"a": YES}))
    client.app.state.verifier._capacity = 0  # type: ignore[attr-defined]
    assert client.post("/v1/verify", json=payload).status_code == 503


def test_inference_failure_returns_no_verdict(tmp_path: Path) -> None:
    class Broken:
        version = "fake-broken"

        def score(self, pairs: Sequence[Pair]) -> list[Scored]:
            raise VerificationError("model failure")

    manifest, index_path, index = kit.build(tmp_path)
    payload = _request(kit.passage_id(index, "s-observatory"), "a")
    response = kit.client(manifest, index_path, Broken()).post("/v1/verify", json=payload)
    assert response.status_code == 503 and "results" not in response.json()


def test_golden_examples_match_the_schema() -> None:
    for name, definition in (
        ("request", "request"),
        ("response", "response"),
        ("unavailable", "error"),
    ):
        value = json.loads((CONTRACT / "examples" / f"{name}.json").read_text(encoding="utf-8"))
        _schema(definition).validate(value)
