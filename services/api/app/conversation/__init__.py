"""Conversational answer engine (Phase 06).

Answers follow-up questions from newly retrieved passages, shows exact
citations and withholds unsupported generated claims. The mode is separately
disabled by default and never changes the extractive surface.
"""

from __future__ import annotations

ALIGNMENT_VERSION = "sentence-window-1"
CONVERSATION_POLICY_VERSION = "conversation-policy-1"
TRANSPORT_SCHEMA_VERSION = "1"


class ConversationError(Exception):
    """A conversation input, configuration or run failed a closed check."""
