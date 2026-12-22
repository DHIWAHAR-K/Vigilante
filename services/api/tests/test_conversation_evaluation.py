"""Frozen end-to-end suite and development harness tests (milestone 7)."""

from __future__ import annotations

from pathlib import Path

from app.conversation.evaluation import (
    EXPECTED_CLASS_COUNTS,
    development_e2e,
    load_turns,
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
