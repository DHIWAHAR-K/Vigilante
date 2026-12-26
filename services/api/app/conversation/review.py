"""Offline human review packet built from saved outputs only.

Corrections r01, instruction 4: the packet is assembled from the frozen turn
identities and the saved conversational traces, never from a fresh run. Every
turn ID maps to exactly one disposition. Drafts, handle-to-passage mappings
and exact cited evidence are included when the traces provide them; when the
evidence cannot be reconstructed the turn is marked blocked with missing-data
flags and the missing inputs are requested instead of being replaced by
automated proxy labels. The saved evaluation records are never overwritten:
the packet and its summary are separate versioned files.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.conversation import ConversationError
from app.conversation.evaluation import TURNS_PATH, build_fixture_index
from app.neural_ranking.settings import file_sha256, read_json, write_json

PACKET_VERSION = "conversation-review-packet-1"
DATA_ROOT = Path(__file__).resolve().parents[4] / "data" / "conversation"
TRACES_PATH = DATA_ROOT / "reports" / "e2e-traces.json"
PACKET_JSON = DATA_ROOT / "reports" / "human-review-packet-v1.json"
PACKET_MD = DATA_ROOT / "reports" / "human-review-packet-v1.md"

DISABLED_GATE_STATEMENT = (
    "The saved end-to-end run had the automatic support gate disabled; "
    "disabled output cannot measure an enabled-policy effect. Answer "
    "correctness and claim support require paired human judgment, and no "
    "automated proxy labels are used."
)


def build_review_packet(
    turns: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]] | None,
    *,
    index: Any = None,
) -> dict[str, Any]:
    """Map every frozen turn ID to exactly one review disposition."""
    by_id = {trace.get("id"): trace for trace in traces or []}
    entries: list[dict[str, Any]] = []
    dispositions: Counter[str] = Counter()
    for turn in turns:
        expected = turn.get("expected", {})
        trace = by_id.get(turn["id"])
        missing: list[str] = []
        draft = None
        setup_drafts: list[dict[str, Any]] = []
        terminal = None
        approved_claims: list[dict[str, Any]] = []
        disposition = "blocked_missing_evidence"
        if trace is None:
            missing.append("trace")
            missing.append("draft")
            missing.append("terminal_decision")
        else:
            disposition = trace.get("disposition") or "blocked_missing_evidence"
            draft = trace.get("draft")
            setup_drafts = list(trace.get("setup_drafts", []))
            events = trace.get("events", [])
            terminal = next(
                (event for event in reversed(events) if event.get("type") in ("result", "error")),
                None,
            )
            if terminal is None:
                missing.append("terminal_decision")
            if draft is None and disposition in ("answered", "abstained"):
                missing.append("draft")
            if disposition == "answered" and terminal is not None:
                approved_claims = _approved_claims(terminal.get("result") or {}, index)
        dispositions[disposition] += 1
        entries.append(
            {
                "turn_id": turn["id"],
                "class": turn["class"],
                "question": turn["question"],
                "expected": {
                    key: expected.get(key)
                    for key in (
                        "answerable",
                        "facts",
                        "acceptable_sources",
                        "clarification",
                        "abstain",
                        "fault",
                    )
                },
                "disposition": disposition,
                "missing_data": missing,
                "setup_drafts": setup_drafts,
                "draft": draft,
                "terminal_decision": (
                    {
                        "type": terminal["type"],
                        "status": terminal.get("result", {}).get("status")
                        if terminal is not None and terminal.get("type") == "result"
                        else None,
                        "code": terminal.get("code") if terminal is not None else None,
                    }
                    if terminal is not None
                    else None
                ),
                "approved_claims": approved_claims,
                "human_labels": {
                    "before_after_correctness": None,
                    "claim_support": None,
                },
            }
        )
    blocked = [entry for entry in entries if entry["missing_data"]]
    return {
        "version": PACKET_VERSION,
        "statement": DISABLED_GATE_STATEMENT,
        "human_labels": {
            "before_after_correctness": "pending",
            "claim_support": "pending",
            "method": "human judgment only; no automated proxy labels",
        },
        "turn_count": len(turns),
        "dispositions": dict(dispositions),
        "blocked": bool(blocked),
        "blocked_turn_count": len(blocked),
        "blockers": sorted({flag for entry in blocked for flag in entry["missing_data"]}),
        "entries": entries,
    }


def _approved_claims(result: dict[str, Any], index: Any) -> list[dict[str, Any]]:
    """Each approved claim with its citation and the exact cited evidence."""
    citations = {citation["number"]: citation for citation in result.get("citations", [])}
    claims: list[dict[str, Any]] = []
    for claim in result.get("answer_claims", []):
        citation = citations.get(claim.get("citation"))
        entry: dict[str, Any] = {
            "claim_id": claim.get("claim_id"),
            "text": claim.get("text"),
            "citation": claim.get("citation"),
            "passage_id": citation.get("passage_id") if citation else None,
            "title": citation.get("title") if citation else None,
            "source_url": citation.get("source_url") if citation else None,
            "cited_text": None,
        }
        if citation is not None and index is not None:
            passage = index.passages.get(citation.get("passage_id"))
            if passage is not None:
                text = passage["text"]
                start, end = int(citation["start"]), int(citation["end"])
                if 0 <= start <= end <= len(text):
                    entry["cited_text"] = text[start:end]
        claims.append(entry)
    return claims


def write_review_packet(
    turns_path: Path | None = None,
    traces_path: Path | None = None,
    packet_json: Path | None = None,
    packet_md: Path | None = None,
) -> dict[str, Any]:
    """Build the packet from saved outputs and write the versioned summary.

    Never overwrites evaluation records: the packet files are separate. When
    the traces are missing the packet is still written with every turn marked
    blocked and the missing inputs requested.
    """
    turns_path = turns_path or TURNS_PATH
    traces_path = traces_path or TRACES_PATH
    document = read_json(turns_path)
    turns = document.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ConversationError("the frozen turn suite is missing or empty")
    traces: list[dict[str, Any]] | None = None
    if traces_path.is_file():
        loaded = read_json(traces_path)
        if isinstance(loaded, list):
            traces = loaded
    index, _ = build_fixture_index()
    packet = build_review_packet(turns, traces, index=index)
    packet["built_from"] = {
        "turns": str(turns_path),
        "turns_sha256": file_sha256(turns_path),
        "traces": str(traces_path) if traces is not None else None,
        "traces_sha256": file_sha256(traces_path) if traces is not None else None,
    }
    if traces is None:
        packet["blockers"] = sorted(
            set(packet["blockers"])
            | {
                "the saved traces are missing; drafts and terminal decisions "
                f"cannot be reconstructed (expected at {traces_path})"
            }
        )
    packet_json = packet_json or PACKET_JSON
    packet_md = packet_md or PACKET_MD
    packet_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(packet_json, packet)
    packet_md.write_text(_render_markdown(packet), encoding="utf-8")
    return packet


def _render_markdown(packet: dict[str, Any]) -> str:
    lines = [
        "# Phase 06 human review packet (v1)",
        "",
        packet["statement"],
        "",
        f"- Turns: {packet['turn_count']}, dispositions: {packet['dispositions']}",
        f"- Blocked turns: {packet['blocked_turn_count']}",
        f"- Missing inputs requested: {', '.join(packet['blockers']) or 'none'}",
        "- Human labels pending: before/after correctness and claim support.",
        "",
        "| Turn | Class | Disposition | Missing data |",
        "| --- | --- | --- | --- |",
    ]
    for entry in packet["entries"]:
        missing = ", ".join(entry["missing_data"]) or "none"
        lines.append(
            f"| {entry['turn_id']} | {entry['class']} | {entry['disposition']} | {missing} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "DISABLED_GATE_STATEMENT",
    "PACKET_JSON",
    "PACKET_MD",
    "PACKET_VERSION",
    "TRACES_PATH",
    "TURNS_PATH",
    "build_review_packet",
    "write_review_packet",
]
