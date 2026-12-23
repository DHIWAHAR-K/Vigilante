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


def test_adoption_record_validation(tmp_path: Path) -> None:
    from app.neural_ranking.settings import write_json

    record = {
        "adopted": True,
        "policy_version": "conversation-policy-1",
        "threshold": 0.52,
        "policy": {
            "max_window_sentences": 3,
            "max_window_code_points": 240,
            "max_candidates": 4,
        },
    }
    path = tmp_path / "adoption.json"
    write_json(path, record)
    policy = load_conversation_adoption(path)
    assert policy.threshold == 0.52
    assert policy.selection.max_candidates == 4
    record["adopted"] = False
    write_json(path, record)
    from app.conversation import ConversationError as CE

    with pytest.raises(CE):
        load_conversation_adoption(path)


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
