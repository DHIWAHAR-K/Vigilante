"""PyTorch and Transformers implementations, loaded only on demand.

Optional dependencies are imported dynamically so default installs and strict
typing do not need them. Models load from verified local directories only:
no network access, no remote code, safetensors weights only.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.backends import Vector
from app.neural_ranking.settings import file_sha256

LOAD = {"local_files_only": True, "trust_remote_code": False}


def require(name: str) -> Any:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        return importlib.import_module(name)
    except ImportError:
        raise RankingError(
            f"BLOCKED: optional dependency {name!r} is missing; "
            "run: cd services/api && uv sync --locked --group ranking"
        ) from None


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` once; an explicit unavailable device is an error."""
    torch = require("torch")
    mps = bool(torch.backends.mps.is_available())
    if requested == "auto":
        return "mps" if mps else "cpu"
    if requested == "mps" and not mps:
        raise RankingError("MPS was requested but is not available; pass --device cpu explicitly")
    if requested not in ("mps", "cpu"):
        raise RankingError(f"unsupported device {requested!r}")
    return requested


def synchronize(device: str) -> None:
    if device == "mps":
        require("torch").mps.synchronize()


def environment(device: str) -> dict[str, Any]:
    """Software versions and point-in-time allocator counters."""
    torch = require("torch")
    record: dict[str, Any] = {
        "torch": torch.__version__,
        "transformers": require("transformers").__version__,
        "memory": {"method": "not measured on this device"},
    }
    if device == "mps":
        record["memory"] = {
            "method": "torch.mps allocator counters sampled after scoring; not a device peak",
            "current_allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        }
    return record


def directory_revision(directory: Path) -> str:
    """Content identity of a model directory."""
    from app.neural_ranking.settings import digest

    return digest(
        {p.name: file_sha256(p) for p in sorted(directory.iterdir()) if p.is_file()},
    )


def encode_pairs(
    tokenizer: Any, queries: Sequence[str], passages: Sequence[str], max_length: int
) -> tuple[Any, int]:
    """Tokenize pairs identically for every arm, preserving query tokens.

    Only the passage is truncated unless the query alone cannot fit.
    Returns the batch and the number of pairs that needed truncation.
    """
    special = int(tokenizer.num_special_tokens_to_add(pair=True))
    features: list[Any] = []
    truncated = 0
    for query, passage in zip(queries, passages, strict=True):
        query_length = len(tokenizer.encode(query, add_special_tokens=False))
        total = query_length + len(tokenizer.encode(passage, add_special_tokens=False)) + special
        strategy = "only_second" if query_length + special < max_length else "longest_first"
        truncated += total > max_length
        features.append(tokenizer(query, passage, truncation=strategy, max_length=max_length))
    return tokenizer.pad(features, padding=True, return_tensors="pt"), truncated


class TorchEncoder:
    """Mean-pooled, L2-normalized sentence encoder with exact cosine scoring."""

    def __init__(
        self, directory: Path, revision: str, device: str, max_length: int, batch_size: int
    ) -> None:
        self._torch = require("torch")
        transformers = require("transformers")
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.revision = revision
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(directory), **LOAD)
        self.model = transformers.AutoModel.from_pretrained(
            str(directory), use_safetensors=True, dtype=self._torch.float32, **LOAD
        )
        self.model.to(device).eval()
        self.dimension = int(self.model.config.hidden_size)
        self._matrix: tuple[int, Any] | None = None

    def identity(self) -> dict[str, Any]:
        return {
            "model_revision": self.revision,
            "tokenizer_revision": self.revision,
            "pooling": "mean-l2",
            "max_length": self.max_length,
            "dtype": "float32",
        }

    def encode(self, texts: Sequence[str]) -> tuple[list[Vector], int]:
        torch = self._torch
        vectors: list[Vector] = []
        truncated = 0
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            truncated += sum(
                len(ids) > self.max_length for ids in self.tokenizer(batch)["input_ids"]
            )
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(normalized.cpu().tolist())
        return vectors, truncated

    def similarities(self, query: Vector, matrix: Sequence[Vector]) -> list[float]:
        torch = self._torch
        if self._matrix is None or self._matrix[0] != id(matrix):
            tensor = torch.tensor(matrix, dtype=torch.float32, device=self.device)
            self._matrix = (id(matrix), tensor)
        vector = torch.tensor(query, dtype=torch.float32, device=self.device)
        return list((self._matrix[1] @ vector).cpu().tolist())

    def synchronize(self) -> None:
        synchronize(self.device)


class TorchScorer:
    """Single-logit cross-encoder scorer."""

    def __init__(self, directory: Path, device: str, max_length: int, batch_size: int) -> None:
        self._torch = require("torch")
        transformers = require("transformers")
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.truncated_pairs = 0
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(directory), **LOAD)
        self.model = transformers.AutoModelForSequenceClassification.from_pretrained(
            str(directory), use_safetensors=True, dtype=self._torch.float32, **LOAD
        )
        if int(self.model.config.num_labels) != 1:
            raise RankingError("the reranker must produce exactly one logit")
        self.model.to(device).eval()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            inputs, truncated = encode_pairs(
                self.tokenizer, [query] * len(batch), batch, self.max_length
            )
            self.truncated_pairs += truncated
            with self._torch.inference_mode():
                logits = self.model(**inputs.to(self.device)).logits.squeeze(-1)
            scores.extend(float(value) for value in logits.cpu().tolist())
        return scores

    def synchronize(self) -> None:
        synchronize(self.device)
