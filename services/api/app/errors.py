"""Stable error codes for Vigilante bundle validation.

The codes below are part of the public contract shared with the TypeScript
runtime in apps/web. They must never be renamed or renumbered; new codes may
only be appended in a new schema version.
"""

from __future__ import annotations

E_PARSE = "E_PARSE"
E_VERSION = "E_VERSION"
E_SCHEMA = "E_SCHEMA"
E_NONFINITE = "E_NONFINITE"
E_DUPLICATE_ID = "E_DUPLICATE_ID"
E_PASSAGE_ID = "E_PASSAGE_ID"
E_SOURCE_MISMATCH = "E_SOURCE_MISMATCH"
E_OFFSETS = "E_OFFSETS"
E_SLICE = "E_SLICE"
E_UNRESOLVED_REF = "E_UNRESOLVED_REF"
E_EXTRA_VERDICT = "E_EXTRA_VERDICT"
E_DUPLICATE_VERDICT = "E_DUPLICATE_VERDICT"
E_MISSING_VERDICT = "E_MISSING_VERDICT"
E_STATUS = "E_STATUS"


class BundleValidationError(Exception):
    """A validation failure carrying a stable error code and a JSON Pointer path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path
