"""Freeze everything that determines the single held-out comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.settings import digest, file_sha256

APP_ROOT = Path(__file__).resolve().parents[1]


def code_hashes() -> dict[str, str]:
    files = sorted((APP_ROOT / "neural_ranking").glob("*.py"))
    files += [
        APP_ROOT / "retrieval" / name for name in ("ranking.py", "corpus.py", "evaluation.py")
    ]
    return {str(p.relative_to(APP_ROOT)): file_sha256(p) for p in files}


def require_frozen(manifest: dict[str, Any], current: dict[str, Any]) -> None:
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if digest(body) != manifest.get("manifest_sha256"):
        raise RankingError("run manifest failed its integrity hash")
    changed = sorted(k for k in set(body) | set(current) if body.get(k) != current.get(k))
    if changed:
        raise RankingError(f"run manifest drift, held-out refused: {', '.join(changed)}")


def claim_held_out(marker: Path, manifest_sha256: str) -> None:
    """Record the one held-out run before scoring; a second attempt is refused."""
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        with marker.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"manifest_sha256": manifest_sha256}) + "\n")
    except FileExistsError:
        raise RankingError(
            f"held-out evaluation already ran ({marker}); it is never repeated or retuned"
        ) from None
