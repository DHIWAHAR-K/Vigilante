"""Human review packet tests (corrections r01, instruction 4).

Synthetic material only: the packet is built from saved outputs, maps every
frozen turn ID to one disposition, marks blocked turns with missing-data
flags, and never uses automated proxy labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.conversation.review import (
    DISABLED_GATE_STATEMENT,
    build_review_packet,
    write_review_packet,
)


def _turn(turn_id: str, *, fault: str | None = None) -> dict[str, Any]:
    return {
        "id": turn_id,
        "class": "outage" if fault else "direct",
        "setup": [],
        "question": f"question for {turn_id}",
        "expected": {
            "answerable": fault is None,
            "facts": ["opened in 1998"],
            "acceptable_sources": ["syn-observatory-history"],
            "clarification": False,
            "abstain": False,
            "fault": fault,
        },
    }


def _trace(
    turn: dict[str, Any],
    *,
    disposition: str = "answered",
    draft: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    events: list[dict[str, Any]] = [{"type": "started"}]
    if result is not None:
        events.append({"type": "result", "result": result})
    if error is not None:
        events.append({"type": "error", **error})
    return {
        "id": turn["id"],
        "class": turn["class"],
        "question": turn["question"],
        "events": events,
        "setup_drafts": [],
        "draft": draft,
        "turn_seconds": 0.1,
        "disposition": disposition,
        "expected": turn["expected"],
    }


def test_packet_without_traces_marks_every_turn_blocked() -> None:
    """Missing traces block the review instead of inventing evidence."""
    turns = [_turn("t1"), _turn("t2", fault="generator")]
    packet = build_review_packet(turns, None)
    assert packet["turn_count"] == 2
    assert packet["blocked"] is True
    assert packet["blocked_turn_count"] == 2
    assert packet["dispositions"] == {"blocked_missing_evidence": 2}
    for entry in packet["entries"]:
        assert entry["missing_data"] == ["trace", "draft", "terminal_decision"]
        assert entry["human_labels"] == {
            "before_after_correctness": None,
            "claim_support": None,
        }
    assert "disabled" in packet["statement"].lower()


def test_packet_maps_each_turn_to_exactly_one_disposition() -> None:
    turns = [_turn("t1"), _turn("t2"), _turn("t3", fault="generator")]
    traces = [
        _trace(
            turns[0],
            disposition="answered",
            draft={"question": "q", "claims": []},
            result={"status": "answered", "answer_claims": [], "citations": []},
        ),
        _trace(
            turns[1],
            disposition="abstained",
            draft={"question": "q", "claims": []},
            result={"status": "abstained", "answer_claims": [], "citations": []},
        ),
        _trace(turns[2], disposition="outage_passed", error={"code": "E_VERIFICATION_FAILED"}),
    ]
    packet = build_review_packet(turns, traces)
    assert packet["blocked"] is False
    assert packet["dispositions"] == {"answered": 1, "abstained": 1, "outage_passed": 1}
    by_id = {entry["turn_id"]: entry for entry in packet["entries"]}
    assert by_id["t1"]["disposition"] == "answered"
    assert by_id["t1"]["draft"] is not None
    assert by_id["t2"]["disposition"] == "abstained"
    assert by_id["t2"]["draft"] is not None
    assert by_id["t2"]["missing_data"] == []
    assert by_id["t3"]["terminal_decision"]["code"] == "E_VERIFICATION_FAILED"


def test_packet_includes_exact_cited_evidence_for_approved_claims() -> None:
    from app.conversation.evaluation import build_fixture_index

    index, _ = build_fixture_index()
    passage_id = next(iter(index.passages))
    passage = index.passages[passage_id]
    start, end = 0, min(40, len(passage["text"]))
    turns = [_turn("t1")]
    result = {
        "status": "answered",
        "answer_claims": [{"claim_id": "c1", "text": passage["text"][start:end], "citation": 1}],
        "citations": [
            {
                "number": 1,
                "passage_id": passage_id,
                "title": "Synthetic source title",
                "source_url": "https://example.invalid/source",
                "start": start,
                "end": end,
            }
        ],
    }
    traces = [_trace(turns[0], draft={"question": "q", "claims": []}, result=result)]
    packet = build_review_packet(turns, traces, index=index)
    entry = packet["entries"][0]
    assert entry["disposition"] == "answered"
    claim = entry["approved_claims"][0]
    assert claim["passage_id"] == passage_id
    assert claim["cited_text"] == passage["text"][start:end]
    assert claim["title"] == "Synthetic source title"


def test_written_packet_requests_missing_inputs_without_overwriting_records(
    tmp_path: Path,
) -> None:
    """The versioned summary is written from saved outputs only; a missing
    traces file is requested, not regenerated."""
    turns_path = tmp_path / "turns.json"
    turns_path.write_text(
        json.dumps({"version": "conversation-e2e-1", "turns": [_turn("t1")]}), encoding="utf-8"
    )
    packet_json = tmp_path / "packet.json"
    packet_md = tmp_path / "packet.md"
    packet = write_review_packet(
        turns_path=turns_path,
        traces_path=tmp_path / "missing-traces.json",
        packet_json=packet_json,
        packet_md=packet_md,
    )
    assert packet["blocked"] is True
    assert packet["blockers"]
    assert packet["built_from"]["traces"] is None
    assert packet["built_from"]["traces_sha256"] is None
    assert packet_json.is_file()
    assert DISABLED_GATE_STATEMENT[:30] in packet_md.read_text(encoding="utf-8")
    assert "t1" in packet_md.read_text(encoding="utf-8")
