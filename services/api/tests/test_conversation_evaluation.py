"""Frozen end-to-end suite and development harness tests (milestone 7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.conversation import CONVERSATION_POLICY_VERSION, ConversationError
from app.conversation.evaluation import (
    E2E_TRACES_DEV,
    EXPECTED_CLASS_COUNTS,
    conversation_policy_from_env,
    development_e2e,
    load_turns,
    real_e2e,
)


def test_the_frozen_suite_has_exactly_the_planned_shape() -> None:
    turns = load_turns()
    assert len(turns) == 50
    classes = [turn["class"] for turn in turns]
    from collections import Counter

    assert dict(Counter(classes)) == EXPECTED_CLASS_COUNTS
    assert len({turn["id"] for turn in turns}) == 50
    for turn in turns:
        if turn["class"] != "outage":
            assert "facts" in turn["expected"] or "clarification" in turn["expected"]
        for setup in turn.get("setup", []):
            assert setup["question"].strip()


def test_development_harness_accounts_for_every_turn() -> None:
    report = development_e2e()
    assert report["counts"]["turns"] == 50
    assert report["metrics"]["outage_failures"] == []
    assert report["metrics"]["isolation_failures"] == []
    assert report["metrics"]["forbidden_phrase_hits"] == []
    assert report["mode"].startswith("development")
    assert Path(report["suite"]).is_file()


def test_real_mode_requires_explicit_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIGILANTE_CONVERSATION_MODEL", raising=False)
    monkeypatch.delenv("VIGILANTE_VERIFIER_ADOPTION", raising=False)
    with pytest.raises(ConversationError, match="VIGILANTE_CONVERSATION_MODEL"):
        real_e2e()
    monkeypatch.setenv("VIGILANTE_CONVERSATION_MODEL", "/nonexistent/model")
    with pytest.raises(ConversationError, match="VIGILANTE_VERIFIER_ADOPTION"):
        real_e2e()


def test_real_mode_policy_falls_back_to_disabled_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without an adopted conversation policy the support gate stays off."""
    import app.conversation.evaluation as evaluation

    manifest = {
        "policy": {
            "max_window_sentences": 3,
            "max_window_code_points": 240,
            "max_candidates": 4,
        }
    }
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.delenv("VIGILANTE_CONVERSATION_ADOPTION", raising=False)
    monkeypatch.setattr(evaluation, "DATA_ROOT", tmp_path)
    policy, mode = conversation_policy_from_env()
    assert policy.threshold is None
    assert policy.selection.max_window_sentences == 3
    assert "support gate disabled" in mode


def test_real_mode_policy_needs_a_manifest_or_adoption(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import app.conversation.evaluation as evaluation

    monkeypatch.delenv("VIGILANTE_CONVERSATION_ADOPTION", raising=False)
    monkeypatch.setattr(evaluation, "DATA_ROOT", tmp_path)
    with pytest.raises(ConversationError, match="manifest"):
        conversation_policy_from_env()


def test_real_mode_policy_prefers_an_adopted_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An adopted record is honoured only with its full evidence chain
    (corrections r02 and r03: complete gate-positive evidence)."""
    import app.conversation.service as service
    from app.conversation.longcontext import LONGCONTEXT_DIR, label_fingerprint, load_cases
    from app.neural_ranking.settings import file_sha256, write_json

    monkeypatch.setattr(service, "_manifest_checkpoint_identity", lambda: "c" * 64)
    policy_record = {
        "alignment_version": "sentence-window-1",
        "max_window_sentences": 2,
        "max_window_code_points": 200,
        "max_candidates": 3,
        "threshold": 0.7,
        "policy_version": CONVERSATION_POLICY_VERSION,
    }
    comparators = {
        "full_passage": {"available": True, "threshold": 0.5, "supported_recall": 0.7},
        "single_sentence": {"available": True, "threshold": 0.5, "supported_recall": 0.6},
    }
    verifier = {
        "checkpoint_revision": "r" * 64,
        "model_version": "fake-test-only",
        "temperature": 1.12,
    }
    write_json(
        tmp_path / "calibration-report.json",
        {"chosen": {"policy": policy_record}, "comparators": comparators, "verifier": verifier},
    )
    manifest = {
        "policy_version": CONVERSATION_POLICY_VERSION,
        "policy": policy_record,
        "comparators": comparators,
        "inputs": {
            "settings_sha256": file_sha256(LONGCONTEXT_DIR.parent / "settings.json"),
            "calibration_sha256": file_sha256(LONGCONTEXT_DIR / "calibration.json"),
            "test_sha256": file_sha256(LONGCONTEXT_DIR / "test.json"),
            "calibration_labels_sha256": label_fingerprint(list(load_cases("calibration")))[
                "labels_sha256"
            ],
            "test_labels_sha256": label_fingerprint(list(load_cases("test")))["labels_sha256"],
            "checkpoint_path": "/synthetic/test-only/checkpoint",
            "checkpoint_sha256": "c" * 64,
        },
        "calibration_report_sha256": file_sha256(tmp_path / "calibration-report.json"),
    }
    write_json(tmp_path / "run-manifest.json", manifest)
    digest = file_sha256(tmp_path / "run-manifest.json")
    (tmp_path / "heldout.lock").write_text(digest + "\n", encoding="utf-8")
    (tmp_path / "scored.lock").write_text(digest + "\n", encoding="utf-8")
    report = {
        "policy_version": CONVERSATION_POLICY_VERSION,
        "adopted": True,
        "reasons": [],
        "policy": policy_record,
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
        "verifier": {
            "checkpoint_revision": "r" * 64,
            "model_version": "fake-test-only",
            "temperature": 1.12,
        },
    }
    (tmp_path / "reports").mkdir()
    write_json(tmp_path / "reports" / "evaluation-test.json", report)
    record = {
        "adopted": True,
        "policy_version": CONVERSATION_POLICY_VERSION,
        "threshold": 0.7,
        "policy": policy_record,
        "report_sha256": file_sha256(tmp_path / "reports" / "evaluation-test.json"),
    }
    path = tmp_path / "adoption.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setenv("VIGILANTE_CONVERSATION_ADOPTION", str(path))
    policy, mode = conversation_policy_from_env()
    assert policy.threshold == 0.7
    assert policy.selection.max_window_sentences == 2
    assert mode == "real (adopted conversation policy)"


def test_traces_attribute_the_scored_turns_draft_not_the_setups() -> None:
    """The captured draft must belong to the scored question, not its setup."""
    development_e2e()
    traces = json.loads(E2E_TRACES_DEV.read_text(encoding="utf-8"))
    assert len(traces) == 50
    for trace in traces:
        if trace["class"] == "outage":
            continue
        draft = trace["draft"]
        if draft is None:
            # A generation failure is accounted for by the event stream.
            continue
        assert draft["question"] == trace["question"], trace["id"]


def _accounting_turn(
    turn_id: str,
    turn_class: str = "direct",
    *,
    answerable: bool = True,
    facts: tuple[str, ...] = (),
    acceptable: tuple[str, ...] = (),
    clarification: bool = False,
    abstain: bool = False,
    fault: str | None = None,
) -> dict[str, object]:
    return {
        "id": turn_id,
        "class": turn_class,
        "setup": [],
        "question": f"question for {turn_id}",
        "expected": {
            "answerable": answerable,
            "facts": list(facts),
            "acceptable_sources": list(acceptable),
            "clarification": clarification,
            "abstain": abstain,
            "fault": fault,
        },
    }


def _answered_result(*claim_texts: str) -> dict[str, object]:
    return {
        "status": "answered",
        "answer_claims": [
            {"claim_id": f"c{index}", "text": text, "citation": 1}
            for index, text in enumerate(claim_texts)
        ],
        "citations": [],
    }


def _abstained_result() -> dict[str, object]:
    return {"status": "abstained", "answer_claims": [], "citations": []}


def test_wrong_answer_with_valid_source_is_not_correctness_or_support() -> None:
    """A well-cited wrong answer never counts as correctness or support."""
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("t1", facts=("opened in 1998",))]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "answered", _answered_result("The observatory closed in 2005."))
    metrics = accounting.metrics()
    assert metrics["answer_correctness"] == "N/A (human review pending)"
    assert metrics["approved_claim_support_precision"] == "N/A (human review pending)"
    assert metrics["supported_reference_fact_recall"] == "N/A (human review pending)"
    assert metrics["reference_fact_coverage"] == "0/1"
    assert metrics["claims_without_expected_fact"] == ["t1:The observatory closed in 2005."]


def test_unexpected_abstention_is_not_a_false_approval() -> None:
    """Abstention on an answerable turn is its own disposition, and the
    reference facts stay in the denominator as omissions."""
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("t1", facts=("fact one", "fact two"))]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "abstained", _abstained_result())
    metrics = accounting.metrics()
    assert metrics["unexpected_abstentions"] == ["t1"]
    assert "false_approvals" not in metrics
    assert metrics["reference_fact_coverage"] == "0/2"
    assert metrics["answer_coverage"] == 0.0


def test_zero_output_keeps_the_denominator() -> None:
    """A turn that produced no claims still owns its expected facts."""
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("t1", facts=("fact one",))]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "abstained", _abstained_result())
    assert accounting.metrics()["reference_fact_coverage"] == "0/1"
    assert accounting.counts()["dispositions"] == {"abstained": 1}


def test_mixed_support_counts_each_fact_and_each_claim() -> None:
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("t1", facts=("alpha", "beta"))]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "answered", _answered_result("covers alpha", "unrelated"))
    metrics = accounting.metrics()
    assert metrics["reference_fact_coverage"] == "1/2"
    assert metrics["approved_claim_count"] == 2
    assert metrics["claims_without_expected_fact"] == ["t1:unrelated"]


def test_failed_answerable_turn_stays_in_its_class_denominator() -> None:
    """A transport failure (for example E_GENERATION_FAILED) remains visible
    in its intended class instead of vanishing from the quality counts."""
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("t1", turn_class="topic_switch", facts=("alpha",))]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "transport_failure", None)
    assert accounting.counts()["by_class"]["topic_switch"] == {"transport_failure": 1}
    assert accounting.metrics()["transport_failures"] == ["t1"]
    assert accounting.metrics()["reference_fact_coverage"] == "0/1"
    assert accounting.counts()["answerable"] == 1


def test_expected_abstention_is_not_flagged_and_answer_is() -> None:
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("t1", answerable=False, abstain=True)]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "abstained", _abstained_result())
    assert accounting.metrics()["unexpected_abstentions"] == []
    accounting.record(turns[0], "answered", _answered_result("claim"))
    assert accounting.metrics()["unexpected_answers"] == ["t1"]


def test_outage_class_is_scored_separately_from_quality() -> None:
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("o1", turn_class="outage", answerable=False, fault="generator")]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "outage_passed", None)
    assert accounting.metrics()["outage_failures"] == []
    assert accounting.counts()["dispositions"] == {"outage_passed": 1}
    assert accounting.facts_total == 0


def test_citation_metrics_count_acceptable_evidence_not_support() -> None:
    from app.conversation.evaluation import _Accounting

    turns = [_accounting_turn("t1", facts=("alpha",), acceptable=("syn-a", "syn-b"))]
    accounting = _Accounting(turns)
    accounting.record(turns[0], "answered", _answered_result("alpha fact"))
    accounting.record_citations(turns[0], {"syn-a", "syn-c"}, {"syn-a", "syn-b"})
    metrics = accounting.metrics()
    assert metrics["citation_precision"] == "1/2"
    assert metrics["citation_recall"] == "1/2"
    assert metrics["approved_claim_support_precision"] == "N/A (human review pending)"
