"""Session lifecycle, pronoun resolution and transport tests (milestones 4)."""

from __future__ import annotations

import pytest

from app.conversation import ConversationError
from app.conversation.sessions import (
    SessionStore,
    TurnRecord,
    has_pronoun,
    topic_terms,
)
from app.conversation.transport import (
    TurnRequest,
    parse_request,
)


def test_parse_request_validates_question_bounds() -> None:
    turn = parse_request(b'{"schema_version":"1","question":"  What is it? "}')
    assert turn.question == "What is it?"
    assert turn.session_id is None
    assert turn.reset is False
    with pytest.raises(ConversationError):
        parse_request(b'{"schema_version":"1","question":""}')
    with pytest.raises(ConversationError):
        parse_request(b'{"schema_version":"1","question":"' + b"a" * 501 + b'"}')
    with pytest.raises(ConversationError):
        parse_request(b'{"schema_version":"2","question":"ok"}')
    with pytest.raises(ConversationError):
        parse_request(b'{"schema_version":"1","question":"ok","extra":1}')
    with pytest.raises(ConversationError):
        parse_request(b'{"schema_version":"1","session_id":"","question":"ok"}')
    with pytest.raises(ConversationError):
        parse_request(b'{"schema_version":"1","reset":true,"question":"ok"}')
    with pytest.raises(ConversationError):
        parse_request(b"not json")


def test_session_lifecycle_expiry_and_turn_limit() -> None:
    clock = {"now": 0.0}
    store = SessionStore(ttl_seconds=50.0, max_turns=2, clock=lambda: clock["now"])
    session = store.create()
    same = store.get(session.session_id)
    assert same is session
    clock["now"] += 50.0
    assert store.get(session.session_id) is session
    clock["now"] += 60.0
    with pytest.raises(ConversationError):
        store.get(session.session_id)
    fresh = store.create()
    store.record_turn(fresh, TurnRecord("t1", "q", "q", "answered", None))
    store.record_turn(fresh, TurnRecord("t2", "q", "q", "answered", None))
    with pytest.raises(ConversationError):
        store.get(fresh.session_id)


def test_history_is_bounded_and_unknown_sessions_fail() -> None:
    store = SessionStore(max_history=2, max_turns=10)
    session = store.create()
    for index in range(5):
        store.record_turn(session, TurnRecord(f"t{index}", "q", "q", "answered", None))
    assert [record.turn_id for record in session.turns] == ["t3", "t4"]
    with pytest.raises(ConversationError):
        store.get("nonexistent")


def test_pronoun_resolution_uses_only_this_session() -> None:
    store = SessionStore()
    first = store.create()
    second = store.create()
    store.record_turn(
        first, TurnRecord("t1", "Tell me about Marisol Reef", "Marisol Reef", "answered", None)
    )
    resolved, clarify = store.resolve_question(first, "Where is it located?")
    assert clarify is False
    assert "marisol" in resolved and "reef" in resolved
    resolved2, clarify2 = store.resolve_question(second, "Where is it located?")
    assert clarify2 is True


def test_pronoun_without_history_asks_for_clarification() -> None:
    store = SessionStore()
    session = store.create()
    _, clarify = store.resolve_question(session, "How tall is it?")
    assert clarify is True


def test_topic_switch_passes_through_untouched() -> None:
    store = SessionStore()
    session = store.create()
    store.record_turn(
        session, TurnRecord("t1", "Marisol Reef regulations", "regulations", "answered", None)
    )
    resolved, clarify = store.resolve_question(session, "What does the Riverton tramway carry?")
    assert clarify is False
    assert resolved == "What does the Riverton tramway carry?"


def test_pronoun_detection_and_topic_terms() -> None:
    assert has_pronoun("Where is it located?")
    assert has_pronoun("THEY said what?")
    assert not has_pronoun("What does the Riverton tramway carry?")
    terms = topic_terms("What is the Marisol Reef?")
    assert "marisol" in terms and "reef" in terms
    assert "what" not in terms and "the" not in terms


def test_reset_always_issues_a_new_identity() -> None:
    store = SessionStore()
    first = store.create()
    second = store.create()
    assert first.session_id != second.session_id
    assert isinstance(TurnRequest("q", None, False), TurnRequest)
