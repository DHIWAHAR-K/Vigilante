#!/usr/bin/env python3
"""Fetch one owner-approved verification artifact into data/verification.

Refuses anything not marked approved in benchmarks/verification/artifacts.json.
No credentials, gated content or remote code.

    cd services/api && uv run --no-sync python ../../scripts/fetch_verification_artifacts.py NAME
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "api"))

from app.neural_ranking import RankingError  # noqa: E402
from app.neural_ranking.artifacts import verify_file  # noqa: E402
from app.verification import VerificationError  # noqa: E402
from app.verification.artifacts import ARTIFACT_ROOT, approved_entry  # noqa: E402


def fetch(name: str) -> None:
    entry = approved_entry(name)
    prefix = "datasets/" if entry["repo_type"] == "dataset" else ""
    for record in entry["files"]:
        target = ARTIFACT_ROOT / name / record["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            url = (
                f"https://huggingface.co/{prefix}{entry['repo']}/resolve/"
                f"{entry['revision']}/{record['name']}"
            )
            partial = target.with_name(target.name + ".part")
            with urllib.request.urlopen(url, timeout=120) as response:
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle, 1 << 20)
            verify_file(partial, record)
            partial.replace(target)
        verify_file(target, record)
        print(f"ok   {name}/{record['name']}")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: fetch_verification_artifacts.py NAME", file=sys.stderr)
        return 2
    try:
        fetch(argv[0])
    except (VerificationError, RankingError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
