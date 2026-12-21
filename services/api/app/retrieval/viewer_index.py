"""Prepare and verify the deterministic local viewer index.

This command reuses the Phase 02 corpus loader, index builder and loader. It
writes the index atomically, reloads it, verifies the manifest digest and
checks that the serialized bytes are stable. It performs no network access.

Usage (from services/api):

    python -m app.retrieval.viewer_index --corpus DIR --index PATH
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from app.retrieval.corpus import load_corpus, manifest_digest, read_manifest
from app.retrieval.errors import RetrievalError
from app.retrieval.ranking import build_index, load_index


def prepare(corpus_dir: Path, index_path: Path) -> dict[str, Any]:
    """Build, write, reload and verify one deterministic local index."""
    manifest_path = corpus_dir / "manifest.json"
    sources, digest = load_corpus(manifest_path)
    built = build_index(sources, digest)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    built.write(index_path)
    reloaded = load_index(index_path)
    reloaded.verify_manifest(manifest_digest(read_manifest(manifest_path)))
    if reloaded.to_json() != built.to_json():
        raise RetrievalError("viewer index did not round-trip deterministically")
    expected = {
        "corpus_name": read_manifest(manifest_path).get("name"),
        "manifest_digest": digest,
        "source_count": len(sources),
        "passage_count": reloaded.n_passages,
        "index_path": str(index_path),
    }
    return expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="prepare a verified local viewer index")
    parser.add_argument("--corpus", required=True, help="corpus directory")
    parser.add_argument("--index", required=True, help="index output path")
    args = parser.parse_args(argv)
    try:
        document = prepare(Path(args.corpus), Path(args.index))
    except RetrievalError as error:
        print(f"viewer index error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(document, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
