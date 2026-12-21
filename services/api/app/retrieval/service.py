"""Process-wide retrieval runtime for the Phase 03 surface.

The API loads one index for the lifetime of the process. ``create_app`` calls
``RetrievalRuntime.load`` once, so requests reuse the same in-memory index and
never rebuild or reload it. A missing, stale or malformed index is recorded as
an unavailable state instead of failing startup: ``/health`` and
``/v1/validate`` keep working, while retrieval endpoints return a safe 503.

Configuration is explicit through environment variables. There is no default
corpus and no fallback between corpora; an unconfigured process simply reports
retrieval as unavailable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from app.retrieval.corpus import manifest_digest, read_manifest
from app.retrieval.errors import RetrievalError
from app.retrieval.ranking import RetrievalIndex, load_index

MANIFEST_ENV = "VIGILANTE_CORPUS_MANIFEST"
INDEX_ENV = "VIGILANTE_CORPUS_INDEX"

UNAVAILABLE_MESSAGE = "Retrieval is unavailable; prepare the local index and restart the API."
INCOMPLETE_CONFIGURATION_MESSAGE = (
    "Retrieval configuration is incomplete; set both corpus manifest and index paths."
)


class RetrievalUnavailable(Exception):
    """Retrieval cannot serve requests in this process."""


@dataclass(frozen=True)
class RetrievalConfig:
    """Explicit local corpus manifest and index paths."""

    manifest_path: Path
    index_path: Path


@dataclass(frozen=True)
class CorpusIdentity:
    """The active corpus identity reported by the transport."""

    name: str
    manifest_digest: str
    source_count: int
    passage_count: int


@dataclass(frozen=True)
class RetrievalSnapshot:
    """A loaded index together with its corpus identity."""

    index: RetrievalIndex
    corpus: CorpusIdentity


def _environment_configuration() -> tuple[RetrievalConfig | None, str | None]:
    manifest = os.environ.get(MANIFEST_ENV)
    index = os.environ.get(INDEX_ENV)
    if not manifest and not index:
        return None, None
    if not manifest or not index:
        return None, INCOMPLETE_CONFIGURATION_MESSAGE
    return RetrievalConfig(manifest_path=Path(manifest), index_path=Path(index)), None


class RetrievalRuntime:
    """Load and hold one retrieval index for the process lifetime."""

    def __init__(
        self,
        config: RetrievalConfig | None,
        *,
        configuration_error: str | None = None,
    ) -> None:
        self._config = config
        self._configuration_error = configuration_error
        self._snapshot: RetrievalSnapshot | None = None
        self._error: RetrievalUnavailable | None = None
        self._loaded = False

    @classmethod
    def from_env(cls) -> RetrievalRuntime:
        """Build a runtime from the documented environment variables."""
        config, configuration_error = _environment_configuration()
        return cls(config, configuration_error=configuration_error)

    @property
    def snapshot(self) -> RetrievalSnapshot | None:
        """The loaded snapshot, or ``None`` when retrieval is unavailable."""
        return self._snapshot

    def load(self) -> None:
        """Load the configured index once; repeated calls are no-ops."""
        if self._loaded:
            return
        self._loaded = True
        if self._configuration_error is not None:
            self._error = RetrievalUnavailable(self._configuration_error)
            return
        if self._config is None:
            self._error = RetrievalUnavailable(UNAVAILABLE_MESSAGE)
            return
        try:
            index = load_index(self._config.index_path)
            manifest = read_manifest(self._config.manifest_path)
            digest = manifest_digest(manifest)
            index.verify_manifest(digest)
            name = manifest.get("name")
            corpus_name = name if isinstance(name, str) and name.strip() else "unnamed corpus"
            self._snapshot = RetrievalSnapshot(
                index=index,
                corpus=CorpusIdentity(
                    name=corpus_name,
                    manifest_digest=digest,
                    source_count=len(index.sources),
                    passage_count=index.n_passages,
                ),
            )
        except (RetrievalError, OSError, ValueError):
            # Paths, manifest contents and tracebacks never reach a client.
            self._error = RetrievalUnavailable(UNAVAILABLE_MESSAGE)

    def require_ready(self) -> RetrievalSnapshot:
        """Return the loaded snapshot or raise a safe unavailable error."""
        self.load()
        if self._snapshot is None:
            message = str(self._error) if self._error is not None else UNAVAILABLE_MESSAGE
            raise RetrievalUnavailable(message)
        return self._snapshot
