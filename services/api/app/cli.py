"""Command-line bundle validator used by the cross-runtime exchange check.

Usage: python -m app.cli <bundle.json>

Prints a single JSON line: {"valid": true} or
{"valid": false, "code": "...", "path": "..."}. Exit status is 0 for a valid
bundle, 1 for an invalid one and 2 for a usage error.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from app.errors import E_PARSE, BundleValidationError
from app.validate import validate_document


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m app.cli <bundle.json>", file=sys.stderr)
        return 2
    try:
        text = Path(argv[1]).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(json.dumps({"valid": False, "code": E_PARSE, "path": "/"}))
        return 1
    except OSError as error:
        print(f"cannot read {argv[1]}: {error}", file=sys.stderr)
        return 2
    try:
        result = validate_document(text)
    except BundleValidationError as error:  # defensive: validate_document catches this
        result = {"valid": False, "code": error.code, "path": error.path}
    payload: dict[str, Any] = {"valid": result["valid"]}
    if not result["valid"]:
        payload["code"] = result["code"]
        payload["path"] = result["path"]
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
