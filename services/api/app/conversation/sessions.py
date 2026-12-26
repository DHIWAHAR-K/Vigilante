"""Short-lived in-memory conversation sessions.

Milestone 4 of Phase 06. Sessions are process-local and short-lived:

- Identity is opaque (server-generated hex) and per-tab: each tab starts its
  own session; there is no shared transcript cache and no cross-session
  lookup. Reset always creates a fresh identity.
- History is bounded (``max_history`` most recent turns) and expires after
  ``ttl_seconds`` of inactivity; a session also dies at ``max_turns``.
- Question text lives only inside the session object. It is never logged,
  cached globally or written to disk.
- Pronoun resolution reads only this session's history; a pronoun with no
  usable history asks for clarification instead of guessing.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.conversation import ConversationError

DEFAULT_TTL_SECONDS = 900.0
DEFAULT_MAX_TURNS = 20
DEFAULT_MAX_HISTORY = 6
DEFAULT_MAX_SESSIONS = 512

_PRONOUNS = frozenset(
    {
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "this",
        "that",
        "these",
        "those",
    }
)
_WORD = re.compile(r"[a-zA-Z']+", re.UNICODE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def has_pronoun(question: str) -> bool:
    """Deterministic pronoun detection for clarification decisions."""
    return any(token.casefold() in _PRONOUNS for token in _WORD.findall(question))


def topic_terms(question: str, limit: int = 8) -> list[str]:
    """Significant words of a question, for pronoun resolution by retrieval."""
    seen: list[str] = []
    for token in _WORD.findall(question):
        folded = token.casefold()
        if folded in _STOPWORDS or folded in _PRONOUNS or folded in seen:
            continue
        seen.append(folded)
        if len(seen) >= limit:
            break
    return seen


@dataclass(frozen=True)
class TurnEvidence:
    """The passages offered to one turn, as stable handles."""

    turn_id: str
    handles: dict[str, str] = field(default_factory=dict)


@dataclass
class TurnRecord:
    """One answered turn; question text never leaves the process."""

    turn_id: str
    question: str
    resolved_question: str
    status: str
    evidence: TurnEvidence | None


@dataclass
class Session:
    """One in-memory conversation with bounded history."""

    session_id: str
    created_at: float
    last_used_at: float
    turns: list[TurnRecord] = field(default_factory=list)

    def is_expired(self, now: float, ttl_seconds: float) -> bool:
        return now - self.last_used_at > ttl_seconds


class SessionStore:
    """Bounded store of short-lived sessions; no shared transcript cache."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_history: int = DEFAULT_MAX_HISTORY,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Any = time.monotonic,
    ) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._max_turns = int(max_turns)
        self._max_history = int(max_history)
        self._max_sessions = int(max_sessions)
        self._sessions: dict[str, Session] = {}
        self._clock = clock

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    @property
    def max_turns(self) -> int:
        return self._max_turns

    def create(self) -> Session:
        """Create a fresh session; the oldest expired one is evicted first."""
        self._purge_expired()
        if len(self._sessions) >= self._max_sessions:
            expired = [
                s for s in self._sessions.values() if s.is_expired(self._clock(), self._ttl_seconds)
            ]
            for session in expired:
                self._sessions.pop(session.session_id, None)
            if len(self._sessions) >= self._max_sessions:
                oldest = min(self._sessions.values(), key=lambda s: s.last_used_at)
                self._sessions.pop(oldest.session_id, None)
        now = self._clock()
        session = Session(
            session_id=uuid.uuid4().hex,
            created_at=now,
            last_used_at=now,
        )
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> Session:
        """Fetch a live session; expired, full or unknown sessions fail closed."""
        if not isinstance(session_id, str) or not session_id:
            raise ConversationError("session_id is required")
        session = self._sessions.get(session_id)
        if session is None:
            raise ConversationError("the session is unknown or has expired; start a new one")
        if session.is_expired(self._clock(), self._ttl_seconds):
            self._sessions.pop(session_id, None)
            raise ConversationError("the session is unknown or has expired; start a new one")
        if len(session.turns) >= self._max_turns:
            raise ConversationError("the session reached its turn limit; start a new one")
        session.last_used_at = self._clock()
        return session

    def record_turn(self, session: Session, record: TurnRecord) -> None:
        session.turns.append(record)
        del session.turns[: max(0, len(session.turns) - self._max_history)]

    def resolve_question(self, session: Session, question: str) -> tuple[str, bool]:
        """Resolve pronouns only from this session; ask when ambiguous.

        Returns the retrieval question and whether clarification is needed.
        A pronoun with no usable history asks for clarification. A resolved
        follow-up is the question plus the significant terms of the previous
        question; an explicit topic switch (no pronouns) passes through
        untouched, so retrieval is always fresh and never inherited.
        """
        if not has_pronoun(question):
            return question, False
        history = session.turns
        if not history:
            return question, True
        terms: list[str] = []
        for record in reversed(history):
            terms = topic_terms(record.resolved_question)
            if terms:
                break
        if not terms:
            return question, True
        return f"{question} {' '.join(terms)}", False

    def _purge_expired(self) -> None:
        now = self._clock()
        for session_id in [
            s.session_id for s in self._sessions.values() if s.is_expired(now, self._ttl_seconds)
        ]:
            self._sessions.pop(session_id, None)

    def active_count(self) -> int:
        self._purge_expired()
        return len(self._sessions)


__all__ = [
    "Session",
    "SessionStore",
    "TurnEvidence",
    "TurnRecord",
    "has_pronoun",
    "topic_terms",
]
