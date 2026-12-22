"""Real PyTorch paths with tiny randomly initialized models; no downloads.

Skipped when the optional ranking group is not installed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from app.neural_ranking.settings import load_settings  # noqa: E402
from app.neural_ranking.torch_backend import TorchEncoder, TorchScorer, require  # noqa: E402
from app.neural_ranking.training import softplus_loss, train  # noqa: E402

WORDS = "[PAD] [UNK] [CLS] [SEP] [MASK] alpha beta gamma delta epsilon zeta eta theta".split()


def _tiny(directory: Path) -> Path:
    torch, transformers = require("torch"), require("transformers")
    torch.manual_seed(0)
    directory.mkdir()
    (directory / "vocab.txt").write_text("\n".join(WORDS) + "\n")
    config = transformers.BertConfig(
        vocab_size=len(WORDS),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=1,
    )
    transformers.BertForSequenceClassification(config).save_pretrained(directory)
    transformers.BertTokenizerFast(str(directory / "vocab.txt")).save_pretrained(directory)
    return directory


def _rows(count: int) -> list[dict[str, str]]:
    words = WORDS[5:]
    return [
        {
            "query": words[i % 4],
            "positive": f"{words[i % 4]} theta",
            "negative": f"{words[4 + i % 4]} " * (1 + i % 3),
        }
        for i in range(count)
    ]


def test_encoder_normalizes_and_counts_truncation(tmp_path: Path) -> None:
    encoder = TorchEncoder(_tiny(tmp_path / "m"), "tiny", "cpu", 8, 2)
    vectors, truncated = encoder.encode(["alpha", "beta " * 20, "gamma delta"])
    assert truncated == 1
    for vector in vectors:
        assert sum(v * v for v in vector) == pytest.approx(1.0, abs=1e-5)
    assert encoder.similarities(vectors[0], vectors)[0] == pytest.approx(1.0, abs=1e-5)


def test_scorer_truncates_passage_before_query(tmp_path: Path) -> None:
    scorer = TorchScorer(_tiny(tmp_path / "m"), "cpu", 8, 2)
    scores = scorer.score("alpha beta", ["gamma", "delta " * 30, "eta"])
    assert len(scores) == 3 and scorer.truncated_pairs == 1
    # A query longer than the budget still tokenizes.
    assert len(scorer.score("alpha " * 30, ["beta"])) == 1


def test_training_checkpoint_round_trip_in_fresh_process(tmp_path: Path) -> None:
    stock = _tiny(tmp_path / "stock")
    before = (stock / "model.safetensors").read_bytes()
    settings: dict[str, Any] = load_settings()
    settings["training"] = {**settings["training"], "learning_rate": 1e-2, "probe_pairs": 4}
    output = tmp_path / "run"
    record = train(stock, output, _rows(64), _rows(8), settings, "cpu", 4)
    assert record["optimizer_steps"] == 4 and record["accumulation_steps"] == 4
    assert record["nonzero_gradients"]
    assert (
        record["validation_after"]["pairwise_loss"] < record["validation_before"]["pairwise_loss"]
    )
    assert (stock / "model.safetensors").read_bytes() == before
    assert record["initial_revision"] != record["trained_revision"]
    code = (
        "import sys; from pathlib import Path;"
        "from app.neural_ranking.settings import load_settings;"
        "from app.neural_ranking.training import reload_check;"
        "s = load_settings(); s['training']['probe_pairs'] = 4;"
        "assert reload_check(Path(sys.argv[1]), s)['passed']"
    )
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code, str(output)], cwd=root, check=True)


def test_tensor_loss_matches_reference() -> None:
    torch = require("torch")
    positive, negative = torch.tensor([2.0, -1.0]), torch.tensor([0.5, 3.0])
    value = torch.nn.functional.softplus(negative - positive).mean().item()
    assert value == pytest.approx(softplus_loss([2.0, -1.0], [0.5, 3.0]), abs=1e-6)
