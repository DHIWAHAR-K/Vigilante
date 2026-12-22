"""Synthetic corpus and fake-model app for verification tests and golden examples."""

from __future__ import annotations

from pathlib import Path

import corpuskit
from fastapi.testclient import TestClient

from app.main import create_app
from app.retrieval.corpus import load_corpus
from app.retrieval.ranking import RetrievalIndex, build_index
from app.retrieval.service import RetrievalConfig, RetrievalRuntime
from app.verification.models import NliModel
from app.verification.policy import Scored
from app.verification.service import ApprovedModel, VerifierRuntime

SOURCES = [
    {
        "source_id": "s-observatory",
        "title": "Observatory history",
        "text": "Starlight Hill Observatory opened in 1998 after a decade of planning.",
        "source_url": "https://observatory.example.invalid/history",
    },
    {
        "source_id": "s-unicode",
        "title": "Café notes",
        "text": "The 🌿 Zoë café in Łódź serves crème brûlée on Fridays.",
    },
]

SUPPORTED_LOGITS = Scored((6.0, 0.0, 0.0))
CONTRADICTED_LOGITS = Scored((0.0, 6.0, 0.0))
INSUFFICIENT_LOGITS = Scored((0.0, 0.0, 6.0))


def build(tmp_path: Path) -> tuple[Path, Path, RetrievalIndex]:
    manifest = corpuskit.write_corpus(tmp_path / "corpus", SOURCES, manifest_name="manifest.json")
    loaded, digest = load_corpus(manifest)
    index = build_index(loaded, digest)
    index_path = tmp_path / "index.json"
    index.write(index_path)
    return manifest, index_path, index


def passage_id(index: RetrievalIndex, source_id: str) -> str:
    return next(key for key, value in index.passages.items() if value["source_id"] == source_id)


def client(
    manifest: Path,
    index_path: Path,
    model: NliModel | None,
    *,
    temperature: float = 1.0,
    threshold: float = 0.9,
) -> TestClient:
    retrieval = RetrievalRuntime(RetrievalConfig(manifest_path=manifest, index_path=index_path))
    approved = None if model is None else ApprovedModel(model, temperature, threshold)
    return TestClient(create_app(retrieval, VerifierRuntime(approved)))
