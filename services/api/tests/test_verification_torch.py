"""Real PyTorch paths with a tiny randomly initialized classifier; no downloads.

Skipped when the optional ranking group is not installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from app.neural_ranking.torch_backend import require  # noqa: E402
from app.verification import LABELS, VerificationError  # noqa: E402
from app.verification.pairs import Pair  # noqa: E402
from app.verification.torch_model import TorchNliModel  # noqa: E402
from app.verification.training import fine_tune, overfit_smoke  # noqa: E402

WORDS = "[PAD] [UNK] [CLS] [SEP] [MASK] alpha beta gamma delta epsilon zeta".split()


def _tiny(directory: Path) -> Path:
    torch, transformers = require("torch"), require("transformers")
    tokenizers = require("tokenizers")
    torch.manual_seed(0)
    core = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]")
    )
    core.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    core.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]", sep_token="[SEP]"
    )
    config = transformers.BertConfig(
        vocab_size=len(WORDS),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
        label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
    )
    transformers.BertForSequenceClassification(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


def _pairs() -> list[Pair]:
    words = WORDS[5:]
    return [Pair(str(i), words[i % 6], words[(i + 1) % 6], LABELS[i % 3]) for i in range(12)]


def test_columns_follow_class_names_and_overlength_is_withheld(tmp_path: Path) -> None:
    model = TorchNliModel(_tiny(tmp_path / "stock"), "cpu", max_length=12)
    assert model.columns == [1, 0, 2]
    long = Pair("long", "alpha " * 30, "beta")
    short, withheld = model.score([Pair("s", "alpha", "beta"), long])
    assert short.logits is not None and len(short.logits) == 3
    assert withheld.logits is None and withheld.reason == "overlength_evidence"


def test_training_saves_a_reloadable_copy(tmp_path: Path) -> None:
    stock = _tiny(tmp_path / "stock")
    original = (stock / "model.safetensors").read_bytes()
    assert overfit_smoke(TorchNliModel(stock, "cpu", 32), _pairs(), 1e-2)["steps"] == 30
    model = TorchNliModel(stock, "cpu", 32)
    output = tmp_path / "tuned"
    record = fine_tune(model, _pairs(), output, learning_rate=1e-3, batch_size=4, epochs=1, seed=42)
    assert record["trained_pairs"] == 12 and record["overlength_filtered"] == 0
    assert (stock / "model.safetensors").read_bytes() == original
    reloaded = TorchNliModel(output, "cpu", 32)
    assert reloaded.version != TorchNliModel(stock, "cpu", 32).version
    for first, second in zip(model.score(_pairs()), reloaded.score(_pairs()), strict=True):
        assert first.logits == pytest.approx(second.logits, abs=1e-5)
    with pytest.raises(VerificationError, match="overwrite"):
        fine_tune(model, _pairs(), output, learning_rate=1e-3, batch_size=4, epochs=1, seed=42)
