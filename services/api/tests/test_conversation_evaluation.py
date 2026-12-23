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
    record = {
        "adopted": True,
        "policy_version": CONVERSATION_POLICY_VERSION,
        "threshold": 0.7,
        "policy": {
            "max_window_sentences": 2,
            "max_window_code_points": 200,
            "max_candidates": 3,
        },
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
