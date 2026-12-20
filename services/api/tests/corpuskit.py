"""Shared helpers for building small synthetic retrieval corpora in tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.retrieval.corpus import CHUNKER_VERSION, MANIFEST_VERSION, sha256_text


def write_corpus(
    directory: Path,
    sources: list[dict[str, Any]],
    *,
    manifest_name: str = "manifest.json",
) -> Path:
    """Write a synthetic corpus into ``directory`` and return the manifest path."""
    directory.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for source in sources:
        text = source["text"]
        extracted_path = f"{source['source_id']}.txt"
        (directory / extracted_path).write_text(text, encoding="utf-8")
        digest = source.get("extracted_sha256", sha256_text(text))
        records.append(
            {
                "source_id": source["source_id"],
                "title": source.get("title", f"Title for {source['source_id']}"),
                "revision": source.get("revision", "test-1"),
                "source_url": source.get(
                    "source_url", f"https://example.invalid/{source['source_id']}"
                ),
                "acquisition_method": "authored-synthetic",
                "acquired_at": "2026-12-20T12:00:00Z",
                "attribution": "Vigilante synthetic test content",
                "license_url": None,
                "redistribution": "permitted",
                "raw_sha256": digest,
                "extracted_sha256": digest,
                "extractor_version": "test-manual-1",
                "chunker_version": source.get("chunker_version", CHUNKER_VERSION),
                "extracted_path": extracted_path,
            }
        )
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": "test-corpus",
        "sources": records,
    }
    manifest_path = directory / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
