"""Citation-faithfulness verification (Phase 05).

Judges whether one cited passage supports, contradicts or does not settle one
claim. It is not a truth judgment and not an answer-relevance score. Nothing in
this package imports optional ML dependencies at import time.
"""

from __future__ import annotations

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
INSUFFICIENT = "insufficient"
LABELS: tuple[str, str, str] = (SUPPORTED, CONTRADICTED, INSUFFICIENT)
POLICY_VERSION = "verification-policy-1"


class VerificationError(Exception):
    """A verification input, artifact or run failed a closed check."""
