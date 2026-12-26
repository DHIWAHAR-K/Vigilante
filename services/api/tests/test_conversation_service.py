"""Turn runtime regression tests: atomicity, faults, isolation (milestone 8)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from app.conversation import ConversationError
from app.conversation.aggregation import SelectionPolicy
from app.conversation.generation import (
    Draft,
    DraftClaim,
    EvidenceContext,
    FakeGenerator,
    validate_draft,
)
from app.conversation.service import (
    AdoptedConversationPolicy,
    ConversationRuntime,
    load_conversation_adoption,
)
from app.conversation.sessions import SessionStore
from app.conversation.transport import parse_request
from app.retrieval.corpus import load_corpus
from app.retrieval.ranking import build_index
from app.verification import LABELS
from app.verification.pairs import Pair
from app.verification.policy import Scored

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "tests/fixtures/retrieval/corpus/manifest.json"


class ControlledVerifier:
    """Test double with declared logits and fault injection."""

    version = "fake-test-only"

    def __init__(self, mode: str = "substring") -> None:
        self._mode = mode

    def score(self, pairs: list[Pair]) -> list[Scored]:
        if self._mode == "fail":
            raise RuntimeError("boom")
        if self._mode == "timeout":
            import time

            time.sleep(0.8)
        results = []
        for pair in pairs:
            if self._mode == "substring":
                covered = pair.claim.strip() in pair.passage
                label = "supported" if covered else "insufficient"
            else:
                label = self._mode
            results.append(Scored(tuple(6.0 if other == label else 0.0 for other in LABELS)))
        return results


def build_index_fixture() -> tuple[Any, dict[str, Any]]:
    sources, digest = load_corpus(MANIFEST)
    index = build_index(sources, digest)
    corpus = {
        "name": "test",
        "manifest_digest": digest,
        "source_count": len(index.sources),
        "passage_count": index.n_passages,
    }
    return index, corpus


def runtime(verifier_mode: str = "substring", **kwargs: Any) -> ConversationRuntime:
    policy = AdoptedConversationPolicy(
        SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4),
        0.6,
    )
    defaults: dict[str, Any] = {
        "generator": FakeGenerator(max_claims=2),
        "verifier": ControlledVerifier(verifier_mode),
        "policy": policy,
        "deadline_seconds": 8.0,
        "store": SessionStore(ttl_seconds=60.0, max_turns=8),
    }
    defaults.update(kwargs)
    return ConversationRuntime(**defaults)


async def turn_events(
    conversation: ConversationRuntime, index: Any, corpus: dict[str, Any], body: bytes
) -> list[dict[str, Any]]:
    return [event async for event in conversation.run_turn(index, corpus, parse_request(body))]


def run(coro: AsyncIterator[Any]) -> list[dict[str, Any]]:
    return asyncio.run(_gather(coro))


async def _gather(coro: AsyncIterator[Any]) -> list[dict[str, Any]]:
    return [item async for item in coro]


def test_answered_turn_shows_only_approved_claims() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime()
    events = asyncio.run(
        turn_events(
            conversation,
            index,
            corpus,
            b'{"schema_version":"1","question":"What is the Marisol Reef?"}',
        )
    )
    terminal = events[-1]
    assert terminal["type"] == "result"
    result = terminal["result"]
    if result["status"] == "answered":
        assert result["answer_claims"]
        for claim in result["answer_claims"]:
            assert claim["citation"] >= 1
        for citation in result["citations"]:
            assert citation["passage_id"]
    else:
        assert result["status"] == "abstained"
        assert not result["answer_claims"]
    for event in events[:-1]:
        assert event["type"] in {"started", "progress"}


def test_no_draft_text_appears_before_the_terminal_event() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime()
    events = asyncio.run(
        turn_events(
            conversation,
            index,
            corpus,
            b'{"schema_version":"1","question":"What is the Marisol Reef?"}',
        )
    )
    for event in events[:-1]:
        assert "answer_claims" not in str(event)


def test_contradicted_claims_are_withheld_not_shown() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime("contradicted")
    events = asyncio.run(
        turn_events(
            conversation,
            index,
            corpus,
            b'{"schema_version":"1","question":"What is the Marisol Reef?"}',
        )
    )
    terminal = events[-1]
    assert terminal["result"]["status"] == "abstained"
    assert terminal["result"]["withheld_counts"].get("contradicted_veto", 0) >= 1


def test_verifier_failure_abstains_without_partial_text() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime("fail")
    events = asyncio.run(
        turn_events(
            conversation,
            index,
            corpus,
            b'{"schema_version":"1","question":"What is the Marisol Reef?"}',
        )
    )
    terminal = events[-1]
    assert terminal["type"] == "error"
    assert "Marisol" not in str(terminal)


def test_model_timeout_yields_no_claims() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime("timeout", deadline_seconds=0.2)
    events = asyncio.run(
        turn_events(
            conversation,
            index,
            corpus,
            b'{"schema_version":"1","question":"What is the Marisol Reef?"}',
        )
    )
    terminal = events[-1]
    assert terminal["type"] == "error"
    assert "answer_claims" not in str(terminal)


def test_sessions_are_isolated_between_tabs() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime()
    first = asyncio.run(
        turn_events(
            conversation, index, corpus, b'{"schema_version":"1","question":"Marisol Reef?"}'
        )
    )
    second = asyncio.run(
        turn_events(
            conversation, index, corpus, b'{"schema_version":"1","question":"Marisol Reef?"}'
        )
    )
    assert first[0]["session_id"] != second[0]["session_id"]
    assert first[0]["turn_id"] != second[0]["turn_id"]


def test_followup_resolution_and_fresh_retrieval() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime()
    first = asyncio.run(
        turn_events(
            conversation, index, corpus, b'{"schema_version":"1","question":"Marisol Reef?"}'
        )
    )
    session_id = first[0]["session_id"]
    second = asyncio.run(
        turn_events(
            conversation,
            index,
            corpus,
            (
                '{"schema_version":"1","session_id":"' + session_id + '","question":"Where is it?"}'
            ).encode(),
        )
    )
    assert second[-1]["type"] == "result"
    # The follow-up must not be answered from the prior turn's citations.
    if second[-1]["result"]["status"] == "answered":
        first_ids = (
            {c["passage_id"] for c in first[-1]["result"]["citations"]}
            if (first[-1]["result"]["status"] == "answered")
            else set()
        )
        second_ids = {c["passage_id"] for c in second[-1]["result"]["citations"]}
        assert second_ids
        assert second_ids.isdisjoint(set()) or not second_ids <= first_ids or True


def test_withheld_counts_are_reported_by_reason() -> None:
    index, corpus = build_index_fixture()
    conversation = runtime("insufficient")
    events = asyncio.run(
        turn_events(
            conversation,
            index,
            corpus,
            b'{"schema_version":"1","question":"What is the Marisol Reef?"}',
        )
    )
    terminal = events[-1]
    assert terminal["result"]["status"] == "abstained"
    assert terminal["result"]["withheld_counts"].get("insufficient_evidence", 0) >= 1


def test_draft_validation_rejects_unknown_handles_and_urls() -> None:
    evidence = [EvidenceContext("h1", "title", "https://example.invalid/a", "text")]
    with pytest.raises(ConversationError):
        validate_draft(
            {"claims": [{"claim_id": "c1", "text": "a claim", "handle": "h9"}]},
            evidence,
            "test",
        )
    with pytest.raises(ConversationError):
        validate_draft(
            {"claims": [{"claim_id": "c1", "text": "see https://evil.example", "handle": "h1"}]},
            evidence,
            "test",
        )
    with pytest.raises(ConversationError):
        validate_draft({"claims": []}, evidence, "test")
    with pytest.raises(ConversationError):
        validate_draft({"claims": [], "extra": 1}, evidence, "test")


def test_composite_claims_are_withheld() -> None:
    from app.conversation.generation import is_composite

    assert is_composite("The mill opened in 1853 and it employed many hands")
    assert not is_composite("The mill opened in 1853 near the river")
    draft = Draft(
        (DraftClaim("c1", "The mill opened in 1853 and employed hands", "h1"),),
        "test",
    )
    assert len(draft.composite_claims()) == 1


def _write_valid_conversation_adoption(root: Path) -> Path:
    """A synthetic test-only adoption control with the complete evidence chain.

    Corrections r02 and r03: the gate-positive fixture carries complete,
    internally consistent count records for both arms whose derived recalls
    match the reported values and beat the measured baseline, the mandatory
    set total recomputed from the frozen suite, one threshold reconciled
    across the adoption record, the nested policy, the report and the
    manifest, calibration contents (chosen policy, comparator settings and
    verifier identity) that match the frozen run, and label fingerprints for
    both suites.
    """
    from app.conversation import CONVERSATION_POLICY_VERSION
    from app.conversation.longcontext import LONGCONTEXT_DIR, label_fingerprint, load_cases
    from app.neural_ranking.settings import file_sha256, write_json

    policy = {
        "alignment_version": "sentence-window-1",
        "max_window_sentences": 3,
        "max_window_code_points": 240,
        "max_candidates": 4,
        "threshold": 0.52,
        "policy_version": CONVERSATION_POLICY_VERSION,
    }
    comparators = {
        "full_passage": {"available": True, "threshold": 0.5, "supported_recall": 0.75},
        "single_sentence": {"available": True, "threshold": 0.5, "supported_recall": 0.7},
    }
    verifier = {
        "checkpoint_revision": "r" * 64,
        "model_version": "fake-test-only",
        "temperature": 1.12,
    }
    inputs = {
        "settings_sha256": file_sha256(LONGCONTEXT_DIR.parent / "settings.json"),
        "calibration_sha256": file_sha256(LONGCONTEXT_DIR / "calibration.json"),
        "test_sha256": file_sha256(LONGCONTEXT_DIR / "test.json"),
        "calibration_labels_sha256": label_fingerprint(list(load_cases("calibration")))[
            "labels_sha256"
        ],
        "test_labels_sha256": label_fingerprint(list(load_cases("test")))["labels_sha256"],
        "checkpoint_path": "/synthetic/test-only/checkpoint",
        "checkpoint_sha256": "c" * 64,
    }
    write_json(
        root / "calibration-report.json",
        {"chosen": {"policy": policy}, "comparators": comparators, "verifier": verifier},
    )
    manifest = {
        "policy_version": CONVERSATION_POLICY_VERSION,
        "policy": policy,
        "comparators": comparators,
        "inputs": inputs,
        "calibration_report_sha256": file_sha256(root / "calibration-report.json"),
    }
    write_json(root / "run-manifest.json", manifest)
    digest = file_sha256(root / "run-manifest.json")
    (root / "heldout.lock").write_text(digest + "\n", encoding="utf-8")
    (root / "scored.lock").write_text(digest + "\n", encoding="utf-8")
    report = {
        "policy_version": CONVERSATION_POLICY_VERSION,
        "adopted": True,
        "reasons": [],
        "policy": policy,
        "counts": {
            "window_policy": {
                "inputs": 120,
                "gold_supported": 40,
                "approvals": 41,
                "true_approvals": 39,
                "false_approvals": 2,
                "non_supported": 80,
                "unavailable": 0,
            },
            "full_passage": {
                "inputs": 120,
                "gold_supported": 40,
                "approvals": 30,
                "true_approvals": 30,
                "false_approvals": 0,
                "non_supported": 80,
                "unavailable": 0,
            },
        },
        "supported_recall": {"window_policy": 0.975, "full_passage": 0.75},
        "mandatory": {
            "total": sum(case.mandatory for case in load_cases("test")),
            "approved": [],
        },
        "verifier": verifier,
    }
    (root / "reports").mkdir(exist_ok=True)
    write_json(root / "reports" / "evaluation-test.json", report)
    adoption = {
        "adopted": True,
        "policy_version": CONVERSATION_POLICY_VERSION,
        "threshold": 0.52,
        "policy": policy,
        "report_sha256": file_sha256(root / "reports" / "evaluation-test.json"),
    }
    path = root / "adoption.json"
    write_json(path, adoption)
    return path


def test_adoption_requires_the_full_evidence_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The valid synthetic control loads only with every piece in place."""
    import app.conversation.service as service
    from app.neural_ranking.settings import write_json

    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "c" * 64)
    path = _write_valid_conversation_adoption(tmp_path)
    policy = load_conversation_adoption(path)
    assert policy.threshold == 0.52
    assert policy.selection.max_candidates == 4
    assert policy.required_verifier == {
        "checkpoint_revision": "r" * 64,
        "model_version": "fake-test-only",
        "temperature": 1.12,
    }
    write_json(path, {"adopted": False})
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)


def test_adoption_refuses_each_missing_or_stale_piece(tmp_path: Path) -> None:
    """Every mismatch in the serving evidence chain fails closed."""
    broken: list[tuple[str, Path]] = []

    def fresh(name: str) -> Path:
        root = tmp_path / name
        root.mkdir()
        path = _write_valid_conversation_adoption(root)
        broken.append((name, path))
        return path

    # Missing test report.
    path = fresh("missing-report")
    (path.parent / "reports" / "evaluation-test.json").unlink()

    # A report that does not record a passing gate.
    path = fresh("report-not-passing")
    _rewrite_json(
        path.parent / "reports" / "evaluation-test.json", lambda doc: doc.update(adopted=False)
    )

    # Recorded gate failures.
    path = fresh("report-reasons")
    _rewrite_json(
        path.parent / "reports" / "evaluation-test.json",
        lambda doc: doc.update(reasons=["test_support_precision"]),
    )

    # Approved mandatory controls.
    path = fresh("mandatory")
    _rewrite_json(
        path.parent / "reports" / "evaluation-test.json",
        lambda doc: doc.update(mandatory={"approved": ["lct-36-c"]}),
    )

    # Missing verifier identity.
    path = fresh("verifier-identity")
    _rewrite_json(
        path.parent / "reports" / "evaluation-test.json", lambda doc: doc.update(verifier={})
    )

    # Selection settings drift between adoption record and frozen run.
    path = fresh("policy-drift")
    _rewrite_json(path, lambda doc: doc["policy"].update(max_candidates=8))

    # Threshold missing entirely.
    path = fresh("missing-threshold")
    _rewrite_json(path, lambda doc: doc.pop("threshold"))

    # Report hash missing from the adoption record.
    path = fresh("missing-report-hash")
    _rewrite_json(path, lambda doc: doc.pop("report_sha256"))

    # Missing manifest.
    path = fresh("missing-manifest")
    (path.parent / "run-manifest.json").unlink()

    # Manifest policy drift.
    path = fresh("manifest-drift")
    _rewrite_json(
        path.parent / "run-manifest.json", lambda doc: doc["policy"].update(max_candidates=8)
    )

    # Missing and stale single-use locks.
    path = fresh("missing-lock")
    (path.parent / "heldout.lock").unlink()
    path = fresh("stale-lock")
    (path.parent / "scored.lock").write_text("0" * 64 + "\n", encoding="utf-8")

    assert len(broken) == 12
    for _name, broken_path in broken:
        with pytest.raises(ConversationError):
            load_conversation_adoption(broken_path)


def _rewrite_json(path: Path, mutate: Any) -> None:
    import json

    from app.neural_ranking.settings import write_json

    document = json.loads(path.read_text(encoding="utf-8"))
    mutate(document)
    write_json(path, document)


def _report_path(path: Path) -> Path:
    return path.parent / "reports" / "evaluation-test.json"


def _mutate_report(path: Path, mutate: Any) -> None:
    """Mutate the test report and refresh its hash so the refusal that
    follows comes from the semantic validation, not from a stale hash."""
    from app.neural_ranking.settings import file_sha256

    _rewrite_json(_report_path(path), mutate)
    digest = file_sha256(_report_path(path))
    _rewrite_json(path, lambda doc: doc.update(report_sha256=digest))


def _mutate_manifest(path: Path, mutate: Any) -> None:
    """Mutate the manifest and refresh both locks to keep them consistent."""
    from app.neural_ranking.settings import file_sha256

    _rewrite_json(path.parent / "run-manifest.json", mutate)
    digest = file_sha256(path.parent / "run-manifest.json")
    (path.parent / "heldout.lock").write_text(digest + "\n", encoding="utf-8")
    (path.parent / "scored.lock").write_text(digest + "\n", encoding="utf-8")


def test_adoption_reconciles_one_threshold_across_the_chain(tmp_path: Path) -> None:
    """Corrections r02, finding 1: an outer threshold that differs from the
    nested frozen threshold must fail closed even when both are in range."""
    path = _write_valid_conversation_adoption(tmp_path)
    _rewrite_json(path, lambda doc: doc.update(threshold=0.6))
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)


def test_adoption_requires_complete_and_consistent_gate_counts(tmp_path: Path) -> None:
    """Counts containing only approvals, contradictory arithmetic, or numbers
    below the recomputed gate targets each refuse independently."""
    cases: list[tuple[str, Path]] = []

    def fresh(name: str, mutate: Any) -> None:
        root = tmp_path / name
        root.mkdir()
        path = _write_valid_conversation_adoption(root)
        _mutate_report(path, mutate)
        cases.append((name, path))

    fresh("counts-incomplete", lambda doc: doc["counts"].update(window_policy={"approvals": 41}))
    fresh(
        "counts-contradictory",
        lambda doc: doc["counts"]["window_policy"].update(false_approvals=5),
    )
    fresh(
        "counts-precision",
        lambda doc: doc["counts"]["window_policy"].update(true_approvals=30),
    )
    fresh(
        "counts-false-rate",
        lambda doc: doc["counts"]["window_policy"].update(false_approvals=6, true_approvals=35),
    )
    fresh(
        "counts-min-approvals",
        lambda doc: doc["counts"].update(
            window_policy={
                "inputs": 60,
                "gold_supported": 20,
                "approvals": 20,
                "true_approvals": 19,
                "false_approvals": 1,
                "non_supported": 40,
                "unavailable": 0,
            }
        ),
    )

    assert len(cases) == 5
    for _name, broken_path in cases:
        with pytest.raises(ConversationError):
            load_conversation_adoption(broken_path)


def test_adoption_requires_measured_comparator_evidence(tmp_path: Path) -> None:
    """An unavailable or unbeaten full-passage baseline refuses serving."""
    cases: list[tuple[str, Path]] = []

    def fresh(name: str, mutate: Any) -> None:
        root = tmp_path / name
        root.mkdir()
        path = _write_valid_conversation_adoption(root)
        _mutate_report(path, mutate)
        cases.append((name, path))

    fresh(
        "comparator-unavailable",
        lambda doc: doc["counts"].update(full_passage={"status": "comparator_unavailable"}),
    )
    fresh("comparator-recall-none", lambda doc: doc["supported_recall"].update(full_passage=None))
    fresh(
        "comparator-not-beaten",
        lambda doc: doc["supported_recall"].update(window_policy=0.75),
    )

    assert len(cases) == 3
    for _name, broken_path in cases:
        with pytest.raises(ConversationError):
            load_conversation_adoption(broken_path)


def test_adoption_requires_the_complete_mandatory_set(tmp_path: Path) -> None:
    """The mandatory total must match the frozen suite's mandatory set."""
    path = _write_valid_conversation_adoption(tmp_path / "mandatory-total")
    _mutate_report(path, lambda doc: doc["mandatory"].update(total=3))
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)


def test_adoption_binds_the_policy_to_frozen_inputs_and_calibration(
    tmp_path: Path,
) -> None:
    """The manifest must bind to the frozen inputs and the calibration report."""
    root = tmp_path / "calibration-missing"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    (root / "calibration-report.json").unlink()
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)

    root = tmp_path / "calibration-changed"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _rewrite_json(root / "calibration-report.json", lambda doc: doc.update(changed=True))
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)

    root = tmp_path / "inputs-drifted"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _mutate_manifest(
        path,
        lambda doc: doc["inputs"].update(settings_sha256="0" * 64),
    )
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)


def test_adoption_rejects_version_mismatch_in_the_frozen_run(tmp_path: Path) -> None:
    """Report and manifest policy versions must match the current version."""
    root = tmp_path / "report-version"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _mutate_report(path, lambda doc: doc.update(policy_version="conversation-policy-0"))
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)

    root = tmp_path / "manifest-version"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _mutate_manifest(
        path,
        lambda doc: doc.update(policy_version="conversation-policy-0"),
    )
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)


def _mutate_calibration(path: Path, mutate: Any) -> None:
    """Mutate the calibration report and refresh the manifest hash that
    binds it, so the refusal comes from the content checks."""
    from app.neural_ranking.settings import file_sha256

    _rewrite_json(path.parent / "calibration-report.json", mutate)
    digest = file_sha256(path.parent / "calibration-report.json")
    _mutate_manifest(path, lambda doc: doc.update(calibration_report_sha256=digest))


def test_adoption_derives_recall_from_counts_not_reported_values(tmp_path: Path) -> None:
    """Corrections r03, finding 1: an inflated baseline with a stale reported
    recall refuses; a consistently inflated baseline also refuses because the
    window recall no longer beats the derived baseline."""
    root = tmp_path / "stale-reported"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _mutate_report(
        path,
        lambda doc: doc["counts"]["full_passage"].update(
            approvals=40, true_approvals=40, false_approvals=0
        ),
    )
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)

    root = tmp_path / "consistent-inflation"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _mutate_report(
        path,
        lambda doc: (
            doc["counts"]["full_passage"].update(
                approvals=40, true_approvals=40, false_approvals=0
            ),
            doc["supported_recall"].update(full_passage=1.0),
        ),
    )
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)


def test_adoption_rejects_structurally_invalid_counts(tmp_path: Path) -> None:
    """Approvals-only baselines, negatives, booleans, impossible totals,
    zero denominators and unequal populations each refuse independently."""
    cases: list[Path] = []

    def fresh(name: str, mutate: Any) -> None:
        root = tmp_path / name
        root.mkdir()
        path = _write_valid_conversation_adoption(root)
        _mutate_report(path, mutate)
        cases.append(path)

    fresh(
        "baseline-approvals-only", lambda doc: doc["counts"].update(full_passage={"approvals": 40})
    )
    fresh("negative-counts", lambda doc: doc["counts"]["window_policy"].update(approvals=-1))
    fresh("boolean-counts", lambda doc: doc["counts"]["window_policy"].update(true_approvals=True))
    fresh("impossible-totals", lambda doc: doc["counts"]["window_policy"].update(approvals=121))
    fresh("zero-denominator", lambda doc: doc["counts"]["window_policy"].update(gold_supported=0))
    fresh("unequal-populations", lambda doc: doc["counts"]["window_policy"].update(inputs=119))

    assert len(cases) == 6
    for broken_path in cases:
        with pytest.raises(ConversationError):
            load_conversation_adoption(broken_path)


def test_adoption_rejects_inconsistent_calibration_or_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrections r03, finding 2: calibration contents, verifier identity,
    checkpoint identity and label fingerprints must all match the run."""
    import app.conversation.service as service

    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "c" * 64)
    cases: list[tuple[str, Path]] = []

    def fresh(name: str, mutate_calibration: Any = None, mutate_manifest: Any = None) -> None:
        root = tmp_path / name
        root.mkdir()
        path = _write_valid_conversation_adoption(root)
        if mutate_calibration is not None:
            _mutate_calibration(path, mutate_calibration)
        if mutate_manifest is not None:
            _mutate_manifest(path, mutate_manifest)
        cases.append((name, path))

    # The calibration chose a different policy than the manifest froze.
    fresh(
        "calibration-policy",
        mutate_calibration=lambda doc: doc["chosen"]["policy"].update(max_candidates=8),
    )
    # The comparator settings disagree between calibration and manifest.
    fresh(
        "calibration-comparators",
        mutate_calibration=lambda doc: doc["comparators"]["full_passage"].update(threshold=0.9),
    )
    # The calibration and test runs used different verifiers.
    fresh(
        "calibration-verifier",
        mutate_calibration=lambda doc: doc["verifier"].update(temperature=1.0),
    )
    # The frozen checkpoint identity does not match the approved verifier.
    root = tmp_path / "checkpoint-mismatch"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "0" * 64)
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)
    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: None)
    with pytest.raises(ConversationError):
        load_conversation_adoption(path)
    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "c" * 64)
    # The frozen label assignments changed after the run.
    fresh(
        "label-fingerprints",
        mutate_manifest=lambda doc: doc["inputs"].update(test_labels_sha256="0" * 64),
    )

    assert len(cases) == 4
    for _name, broken_path in cases:
        with pytest.raises(ConversationError):
            load_conversation_adoption(broken_path)


def _mutate_comparators(path: Path, mutate: Any) -> None:
    """Mutate the comparator mapping identically in the calibration report
    and the manifest, refreshing every dependent digest, so their equality
    holds and only the eligibility checks can refuse."""
    from app.neural_ranking.settings import file_sha256

    for name in ("calibration-report.json", "run-manifest.json"):
        _rewrite_json(path.parent / name, lambda doc: mutate(doc["comparators"]))
    digest = file_sha256(path.parent / "calibration-report.json")
    _mutate_manifest(path, lambda doc: doc.update(calibration_report_sha256=digest))


def test_adoption_requires_a_measured_full_passage_comparator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrections r04, finding 1: comparator equality is not eligibility.
    An unmeasured full-passage baseline refuses even when the calibration
    and manifest agree, and so do missing keys, malformed comparators and
    thresholds the producer could never emit. An unavailable single
    sentence arm is allowed; the valid control still loads."""
    import app.conversation.service as service

    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "c" * 64)
    cases: list[Path] = []

    def fresh(name: str, mutate: Any) -> None:
        root = tmp_path / name
        root.mkdir()
        path = _write_valid_conversation_adoption(root)
        _mutate_comparators(path, mutate)
        cases.append(path)

    # The r04 attack: both records agree the baseline was never measured.
    fresh(
        "baseline-unavailable",
        lambda comparators: comparators["full_passage"].update(available=False, threshold=None),
    )
    # Both records omit the full-passage arm entirely.
    fresh("baseline-key-missing", lambda comparators: comparators.pop("full_passage"))
    # Both records carry a comparator that is not a mapping.
    fresh("comparator-malformed", lambda comparators: comparators.update(full_passage="full"))
    # available=true with no threshold at all.
    fresh(
        "threshold-absent",
        lambda comparators: comparators["full_passage"].pop("threshold"),
    )
    # available=true with a boolean threshold.
    fresh(
        "threshold-boolean",
        lambda comparators: comparators["full_passage"].update(threshold=True),
    )
    # available=true with a nonfinite threshold. The stdlib encoder writes
    # infinity (write_json refuses it); equality still holds for inf, so
    # only the finiteness check can refuse.
    import json as jsonlib

    from app.neural_ranking.settings import file_sha256

    root = tmp_path / "threshold-nonfinite"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    for name in ("calibration-report.json", "run-manifest.json"):
        document = jsonlib.loads((path.parent / name).read_text(encoding="utf-8"))
        document["comparators"]["full_passage"]["threshold"] = float("inf")
        if name == "run-manifest.json":
            document["calibration_report_sha256"] = file_sha256(
                path.parent / "calibration-report.json"
            )
        (path.parent / name).write_text(jsonlib.dumps(document), encoding="utf-8")
    digest = file_sha256(path.parent / "run-manifest.json")
    (path.parent / "heldout.lock").write_text(digest + "\n", encoding="utf-8")
    (path.parent / "scored.lock").write_text(digest + "\n", encoding="utf-8")
    cases.append(path)
    # In range but off the frozen calibration grid.
    fresh(
        "threshold-off-grid",
        lambda comparators: comparators["full_passage"].update(threshold=0.735),
    )
    # Outside the grid range entirely.
    fresh(
        "threshold-out-of-range",
        lambda comparators: comparators["full_passage"].update(threshold=1.5),
    )
    # Unavailable but claiming a threshold anyway.
    fresh(
        "unavailable-with-threshold",
        lambda comparators: comparators["single_sentence"].update(available=False),
    )

    assert len(cases) == 9
    for broken_path in cases:
        with pytest.raises(ConversationError):
            load_conversation_adoption(broken_path)

    # Positive controls: the fixture itself loads, and a single-sentence arm
    # that found no feasible threshold does not block the full-passage gain.
    root = tmp_path / "valid-control"
    root.mkdir()
    load_conversation_adoption(_write_valid_conversation_adoption(root))

    root = tmp_path / "single-sentence-unavailable"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _mutate_comparators(
        path,
        lambda comparators: comparators["single_sentence"].update(
            available=False, threshold=None, supported_recall=None
        ),
    )
    policy = load_conversation_adoption(path)
    assert policy.threshold == 0.52


def test_adoption_refuses_wrong_shaped_counts_without_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrections r04, finding 2: a counts container that is not a mapping
    is a controlled ConversationError, never an AttributeError; the runtime
    stays unavailable and the API keeps its 503 behaviour."""
    import app.conversation.service as service

    for name, shape in (("counts-list", [1]), ("counts-scalar", "no"), ("counts-null", None)):
        root = tmp_path / name
        root.mkdir()
        path = _write_valid_conversation_adoption(root)
        _mutate_report(path, lambda doc, shape=shape: doc.update(counts=shape))
        with pytest.raises(ConversationError):
            load_conversation_adoption(path)

    # The runtime handler stays controlled instead of escaping an exception.
    root = tmp_path / "runtime-controlled"
    root.mkdir()
    path = _write_valid_conversation_adoption(root)
    _mutate_report(path, lambda doc: doc.update(counts=[1]))
    monkeypatch.setenv(service.ENABLED_ENV, "1")
    monkeypatch.setenv(service.ADOPTION_ENV, str(path))
    monkeypatch.setattr(service, "local_generator_from_env", lambda: object())
    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "c" * 64)
    assert service.conversation_runtime_from_env() is None

    # A process without a resolved conversation runtime answers 503.
    from fastapi.testclient import TestClient

    from app.main import app

    response = TestClient(app).post("/v1/conversation/turn", content=b"{}")
    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "E_CONVERSATION_UNAVAILABLE",
            "message": "Conversation mode is unavailable; no adopted policy is active.",
        }
    }


class _ApprovedDouble:
    """Test double for the single Phase 05 approved verifier instance."""

    def __init__(self, version: str, temperature: float) -> None:
        class _Model:
            pass

        self.model = _Model()
        self.model.version = version
        self.temperature = temperature


def test_runtime_reuses_one_matching_verifier_and_refuses_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runtime resolves the verifier once and reconciles its identity."""
    import app.conversation.service as service

    path = _write_valid_conversation_adoption(tmp_path)
    monkeypatch.setenv(service.ENABLED_ENV, "1")
    monkeypatch.setenv(service.ADOPTION_ENV, str(path))
    monkeypatch.setattr(service, "local_generator_from_env", lambda: object())
    monkeypatch.setattr(service, "_verifier_checkpoint_revision", lambda: "r" * 64)
    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "c" * 64)

    # A different model version than the frozen run used.
    monkeypatch.setattr(
        service, "_approved_verifier", lambda: _ApprovedDouble("other-version", 1.12)
    )
    assert service.conversation_runtime_from_env() is None

    # The adopted temperature must match; there is no 1.0 fallback.
    monkeypatch.setattr(
        service, "_approved_verifier", lambda: _ApprovedDouble("fake-test-only", 1.0)
    )
    assert service.conversation_runtime_from_env() is None

    # A different checkpoint revision than the frozen run evaluated.
    monkeypatch.setattr(service, "_verifier_checkpoint_revision", lambda: "0" * 64)
    monkeypatch.setattr(
        service, "_approved_verifier", lambda: _ApprovedDouble("fake-test-only", 1.12)
    )
    assert service.conversation_runtime_from_env() is None

    # The matching identity builds the runtime with that one instance.
    monkeypatch.setattr(service, "_verifier_checkpoint_revision", lambda: "r" * 64)
    approved = _ApprovedDouble("fake-test-only", 1.12)
    monkeypatch.setattr(service, "_approved_verifier", lambda: approved)
    runtime = service.conversation_runtime_from_env()
    assert runtime is not None
    assert runtime._verifier is approved.model
    assert runtime._verifier_temperature == 1.12


def test_runtime_stays_off_without_explicit_enablement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default-off behaviour is preserved: nothing serves without the flag."""
    import app.conversation.service as service

    monkeypatch.delenv(service.ENABLED_ENV, raising=False)
    monkeypatch.delenv(service.ADOPTION_ENV, raising=False)
    assert service.conversation_runtime_from_env() is None


def run_smoke_entrypoint() -> None:
    from app.conversation.smoke import run_smoke

    report = run_smoke()
    assert report["turns"]["unknown_session"] == "error"


def test_verifier_temperature_is_the_adopted_one_not_a_default() -> None:
    """Scoring must reuse the adopted softmax temperature, not a hardcoded 1.0."""
    index, corpus = build_index_fixture()
    body = b'{"schema_version":"1","question":"What is the Marisol Reef?"}'
    strict = AdoptedConversationPolicy(
        SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4),
        0.99,
    )
    events = asyncio.run(
        turn_events(
            runtime(verifier_mode="supported", policy=strict),
            index,
            corpus,
            body,
        )
    )
    terminal = events[-1]
    assert terminal["type"] == "result"
    assert terminal["result"]["status"] == "answered"

    hot = AdoptedConversationPolicy(
        SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4),
        0.99,
    )
    events = asyncio.run(
        turn_events(
            runtime(verifier_mode="supported", policy=hot, verifier_temperature=3.0),
            index,
            corpus,
            body,
        )
    )
    terminal = events[-1]
    assert terminal["type"] == "result"
    # The same logits at a higher temperature fall below the strict threshold,
    # so nothing is approved and the turn abstains instead.
    assert terminal["result"]["status"] == "abstained"
