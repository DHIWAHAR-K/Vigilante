"""Offline end-to-end conversation smoke with synthetic adapters only.

``make conversation-smoke`` runs scripted turns through the real turn
pipeline over the synthetic retrieval fixture corpus with an explicit fake
generator and fake verifier. It proves the transport contract, session
lifecycle, handle mapping, clarification, abstention and the atomic terminal
event without any model, optional dependency or network access.
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.conversation import ConversationError
from app.conversation.aggregation import SelectionPolicy
from app.conversation.generation import FakeGenerator
from app.conversation.service import (
    AdoptedConversationPolicy,
    ConversationRuntime,
)
from app.conversation.sessions import SessionStore
from app.conversation.transport import parse_request
from app.retrieval.corpus import load_corpus
from app.retrieval.ranking import build_index
from app.verification import LABELS
from app.verification.pairs import Pair
from app.verification.policy import Scored

CORPUS_DIR = "tests/fixtures/retrieval/corpus"


class SmokeVerifier:
    """Approves a claim only when its text appears in the cited window."""

    version = "fake-test-only"

    def score(self, pairs: list[Pair]) -> list[Scored]:
        results: list[Scored] = []
        for pair in pairs:
            covered = pair.claim.strip() in pair.passage
            label = "supported" if covered else "insufficient"
            results.append(Scored(tuple(6.0 if other == label else 0.0 for other in LABELS)))
        return results


def _build() -> tuple[Any, dict[str, Any]]:
    sources, digest = load_corpus(_corpus_path())
    index = build_index(sources, digest)
    corpus = {
        "name": "smoke",
        "manifest_digest": digest,
        "source_count": len(index.sources),
        "passage_count": index.n_passages,
    }
    return index, corpus


def _corpus_path() -> Any:
    from pathlib import Path

    return Path(__file__).resolve().parents[4] / "tests/fixtures/retrieval/corpus/manifest.json"


def _runtime() -> ConversationRuntime:
    policy = AdoptedConversationPolicy(
        SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4),
        0.6,
    )
    return ConversationRuntime(
        generator=FakeGenerator(),
        verifier=SmokeVerifier(),
        policy=policy,
        deadline_seconds=10.0,
        store=SessionStore(ttl_seconds=60.0, max_turns=8),
    )


async def _collect(
    runtime: ConversationRuntime, index: Any, corpus: dict[str, Any], body: bytes
) -> list[dict[str, Any]]:
    events = []
    async for event in runtime.run_turn(index, corpus, parse_request(body)):
        events.append(event)
    return events


def run_smoke() -> dict[str, Any]:
    index, corpus = _build()
    runtime = _runtime()
    report: dict[str, Any] = {"adapters": "synthetic-only", "turns": {}}

    # 1. A direct question over the fixture corpus.
    first = asyncio.run(
        _collect(
            runtime,
            index,
            corpus,
            b'{"schema_version":"1","question":"What is the Marisol Reef? "}',
        )
    )
    session_id = first[0]["session_id"]
    _check_stream(first, "direct")
    report["turns"]["direct"] = _summarize(first)

    # 2. A contextual follow-up with a pronoun, resolved from that session.
    follow_up = asyncio.run(
        _collect(
            runtime,
            index,
            corpus,
            (
                '{"schema_version":"1","session_id":"' + session_id + '",'
                '"question":"Where is it located?"}'
            ).encode(),
        )
    )
    _check_stream(follow_up, "follow-up")
    report["turns"]["follow_up"] = _summarize(follow_up)

    # 3. An explicit topic switch passes through untouched.
    switch = asyncio.run(
        _collect(
            runtime,
            index,
            corpus,
            (
                '{"schema_version":"1","session_id":"' + session_id + '",'
                '"question":"What does the Riverton tramway carry?"}'
            ).encode(),
        )
    )
    _check_stream(switch, "topic-switch")
    report["turns"]["topic_switch"] = _summarize(switch)

    # 4. A pronoun with no history asks for clarification.
    fresh = asyncio.run(
        _collect(
            runtime,
            index,
            corpus,
            b'{"schema_version":"1","question":"How tall is it?"}',
        )
    )
    terminal = fresh[-1]
    if terminal["type"] != "result" or terminal["result"]["status"] != "clarification_requested":
        raise ConversationError("a pronoun without history must ask for clarification")
    report["turns"]["clarification"] = _summarize(fresh)

    # 5. An unknown session is refused.
    unknown = asyncio.run(
        _collect(
            runtime,
            index,
            corpus,
            b'{"schema_version":"1","session_id":"deadbeef","question":"What?"}',
        )
    )
    if unknown[-1]["type"] != "error":
        raise ConversationError("an unknown session must fail closed")
    report["turns"]["unknown_session"] = "error"

    # 6. Reset issues a new identity.
    reset = asyncio.run(
        _collect(
            runtime,
            index,
            corpus,
            (
                '{"schema_version":"1","session_id":"' + session_id + '","reset":true,'
                '"question":"What is the Marisol Reef?"}'
            ).encode(),
        )
    )
    if reset[0]["session_id"] == session_id:
        raise ConversationError("reset must issue a fresh session identity")
    _check_stream(reset, "reset")
    report["turns"]["reset"] = _summarize(reset)
    report["session_counts"] = {
        "before_expiry": runtime.store.active_count(),
    }
    return report


def _check_stream(events: list[dict[str, Any]], name: str) -> None:
    started = events[0]
    if started["type"] != "started" or started["seq"] != 0:
        raise ConversationError(f"{name}: the stream must start with a started event")
    identities = {(event["request_id"], event["session_id"], event["turn_id"]) for event in events}
    if len(identities) != 1:
        raise ConversationError(f"{name}: events mixed identities")
    seqs = [event["seq"] for event in events]
    if seqs != sorted(seqs) or len(set(seqs)) != len(seqs):
        raise ConversationError(f"{name}: sequence numbers must strictly increase")
    for event in events:
        if event["type"] == "progress" and "text" in str(event).lower():
            raise ConversationError(f"{name}: progress events must be metadata only")
    terminal = events[-1]
    if terminal["type"] not in {"result", "error"}:
        raise ConversationError(f"{name}: the terminal event must close the stream")
    for event in events[:-1]:
        if event["type"] == "result":
            raise ConversationError(f"{name}: only the terminal event may carry a result")


def _summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    terminal = events[-1]
    result = terminal.get("result", {})
    return {
        "events": len(events),
        "status": result.get("status", terminal["type"]),
        "approved_claims": len(result.get("answer_claims", [])),
        "citations": len(result.get("citations", [])),
        "withheld_counts": result.get("withheld_counts", {}),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2, sort_keys=True))
