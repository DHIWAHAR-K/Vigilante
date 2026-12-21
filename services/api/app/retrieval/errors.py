"""Shared exception hierarchy for the retrieval package.

``RetrievalError`` marks data and integrity failures (CLI exit 1) with
actionable messages; ``UsageError`` marks invalid command-line input such as
a blank query or a malformed k (CLI exit 2).
"""

from __future__ import annotations


class RetrievalError(Exception):
    """A data or integrity failure; the message is actionable."""


class UsageError(Exception):
    """Invalid command-line input such as a blank query or malformed k."""


class CorpusError(RetrievalError):
    """A corpus or manifest failed validation."""


class EvaluationError(RetrievalError):
    """Invalid evaluation inputs."""
