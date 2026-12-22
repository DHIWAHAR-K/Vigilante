"""Phase 04 neural retrieval, hybrid fusion and reranker research harness.

Nothing here is imported by the API or the retrieval package, and nothing here
imports PyTorch at module import time: the optional ``ranking`` dependency group
is only needed by ``torch_backend`` and ``training`` when they are called.
"""

from app.retrieval.errors import RetrievalError


class RankingError(RetrievalError):
    """An actionable neural-ranking data, integrity or configuration failure."""
