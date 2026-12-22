"""Local, offline sequence-classification scoring (optional dependencies)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.neural_ranking.torch_backend import LOAD, directory_revision, require, synchronize
from app.verification import LABELS
from app.verification.pairs import Pair, model_label_order
from app.verification.policy import Scored

OVERLENGTH = "overlength_evidence"


class TorchNliModel:
    """Passage-as-premise scoring that never truncates evidence or claims."""

    def __init__(self, directory: Path, device: str, max_length: int, batch_size: int = 16) -> None:
        self.torch = require("torch")
        transformers = require("transformers")
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(directory, **LOAD)
        self.model = transformers.AutoModelForSequenceClassification.from_pretrained(
            directory, use_safetensors=True, dtype=self.torch.float32, **LOAD
        )
        self.model.to(device).eval()
        # Column order is taken from class names, never from position.
        order = model_label_order(self.model.config.id2label)
        self.columns = [order.index(label) for label in LABELS]
        self.version = directory_revision(directory)

    def token_length(self, pair: Pair) -> int:
        return len(self.tokenizer(pair.passage, pair.claim, truncation=False)["input_ids"])

    def encode(self, pairs: Sequence[Pair]) -> Any:
        return self.tokenizer(
            [pair.passage for pair in pairs],
            [pair.claim for pair in pairs],
            padding=True,
            truncation=False,
            return_tensors="pt",
        ).to(self.device)

    def score(self, pairs: Sequence[Pair]) -> list[Scored]:
        results: list[Scored] = [Scored(None, OVERLENGTH)] * len(pairs)
        fitting = [i for i, pair in enumerate(pairs) if self.token_length(pair) <= self.max_length]
        self.model.eval()
        with self.torch.inference_mode():
            for start in range(0, len(fitting), self.batch_size):
                indexes = fitting[start : start + self.batch_size]
                logits = self.model(**self.encode([pairs[i] for i in indexes])).logits
                synchronize(self.device)
                for index, row in zip(indexes, logits.cpu().tolist(), strict=True):
                    results[index] = Scored(tuple(float(row[c]) for c in self.columns))
        return results
