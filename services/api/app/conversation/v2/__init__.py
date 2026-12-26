"""Phase 06B Stage A: the v2 evaluation pipeline (offline engineering).

This package is deliberately separate from the Phase 06 (v1) research
commands: separate run roots, IDs, files, settings and commands. Nothing
here executes real model inference, touches the frozen v1 suites for
writing, or enables automatic verification. Every real stage requires an
explicit stage selection, approved inputs, backup receipts and
stage-specific authorization, and fails closed.
"""

from __future__ import annotations

V2_SUITE_VERSION = "conversation-v2-1"
V2_POLICY_VERSION = "conversation-v2-policy-1"

STAGES = ("freeze", "calibration", "evaluation", "trace-export", "label-import")

# The chain a later stage requires before it can be reserved.
STAGE_REQUIRES = {
    "freeze": (),
    "calibration": ("freeze",),
    "evaluation": ("calibration",),
    "trace-export": ("evaluation",),
    "label-import": ("trace-export",),
}

__all__ = [
    "STAGES",
    "STAGE_REQUIRES",
    "V2_POLICY_VERSION",
    "V2_SUITE_VERSION",
]
