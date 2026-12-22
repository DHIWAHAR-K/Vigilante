"""Pairwise fine-tuning of a copy of the stock cross-encoder."""

from __future__ import annotations

import math
import platform
import random
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.settings import digest, read_json, write_json
from app.neural_ranking.torch_backend import (
    LOAD,
    directory_revision,
    encode_pairs,
    require,
    resolve_device,
    synchronize,
)

Triples = Sequence[dict[str, str]]


def softplus_loss(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Reference value of mean softplus(negative - positive), without tensors."""
    values = [
        max(n - p, 0.0) + math.log1p(math.exp(-abs(n - p)))
        for p, n in zip(positive, negative, strict=True)
    ]
    return math.fsum(values) / len(values)


def seeded_order(count: int, seed: int) -> list[int]:
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return order


def _pair_logits(model: Any, tokenizer: Any, batch: Triples, key: str, config: Any) -> Any:
    inputs, _ = encode_pairs(
        tokenizer,
        [row["query"] for row in batch],
        [row[key] for row in batch],
        config["max_pair_length"],
    )
    return model(**inputs.to(model.device)).logits.squeeze(-1)


def _evaluate(model: Any, tokenizer: Any, rows: Triples, config: Any) -> dict[str, float]:
    torch = require("torch")
    model.eval()
    positive: list[float] = []
    negative: list[float] = []
    size = config["effective_batch_triples"]
    with torch.inference_mode():
        for start in range(0, len(rows), size):
            batch = rows[start : start + size]
            positive += _pair_logits(model, tokenizer, batch, "positive", config).cpu().tolist()
            negative += _pair_logits(model, tokenizer, batch, "negative", config).cpu().tolist()
    wins = sum(p > n for p, n in zip(positive, negative, strict=True))
    return {
        "pairwise_loss": softplus_loss(positive, negative),
        "pairwise_accuracy": wins / len(positive),
    }


def _load(directory: Path, device: str) -> tuple[Any, Any]:
    torch = require("torch")
    transformers = require("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(directory), **LOAD)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        str(directory), use_safetensors=True, dtype=torch.float32, **LOAD
    )
    return model.to(device), tokenizer


def _probe(model: Any, tokenizer: Any, rows: Triples, config: Any) -> list[float]:
    torch = require("torch")
    model.eval()
    with torch.inference_mode():
        scores = [
            _pair_logits(model, tokenizer, rows, key, config).cpu().tolist()
            for key in ("positive", "negative")
        ]
    return [float(value) for column in scores for value in column]


def train(
    stock: Path,
    output: Path,
    train_rows: Triples,
    validation_rows: Triples,
    settings: dict[str, Any],
    device: str = "auto",
    microbatch: int | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One sequential run; a concurrent run in the same directory is refused."""
    config = settings["training"]
    effective = config["effective_batch_triples"]
    micro = microbatch or effective
    if not 0 < micro <= effective or effective % micro:
        raise RankingError(f"microbatch must divide the effective batch of {effective}")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "trained").exists():
        raise RankingError(f"{output} already holds a trained checkpoint; use a new directory")
    lock = output / "training.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise RankingError(f"another training run holds {lock}") from None
    try:
        return _train(
            stock, output, train_rows, validation_rows, settings, device, micro, provenance
        )
    finally:
        with suppress(FileNotFoundError):
            lock.unlink()


def _train(
    stock: Path,
    output: Path,
    train_rows: Triples,
    validation_rows: Triples,
    settings: dict[str, Any],
    requested: str,
    micro: int,
    provenance: dict[str, Any] | None,
) -> dict[str, Any]:
    torch = require("torch")
    transformers = require("transformers")
    config = settings["training"]
    effective = config["effective_batch_triples"]
    device = resolve_device(requested)
    torch.manual_seed(settings["seed"])
    model, tokenizer = _load(stock, device)
    model.save_pretrained(output / "initial", safe_serialization=True)
    tokenizer.save_pretrained(output / "initial")
    before = _evaluate(model, tokenizer, validation_rows, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    losses: list[float] = []
    steps = 0
    seen = 0
    nonzero_gradients = False
    synchronize(device)
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = seeded_order(len(train_rows), settings["seed"] + epoch)
        model.train()
        for start in range(0, len(order), effective):
            batch = [train_rows[i] for i in order[start : start + effective]]
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for offset in range(0, len(batch), micro):
                part = batch[offset : offset + micro]
                positive = _pair_logits(model, tokenizer, part, "positive", config)
                negative = _pair_logits(model, tokenizer, part, "negative", config)
                loss = torch.nn.functional.softplus(negative - positive).sum() / len(batch)
                value = float(loss.detach().cpu())
                if not math.isfinite(value):
                    raise RankingError(f"nonfinite loss at optimizer step {steps + 1}")
                loss.backward()
                total += value
            if steps == 0:
                norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
                if not all(math.isfinite(n) for n in norms) or not any(n > 0 for n in norms):
                    raise RankingError("first step produced zero or nonfinite gradients")
                nonzero_gradients = True
            optimizer.step()
            losses.append(total)
            steps += 1
            seen += len(batch)
    synchronize(device)
    seconds = time.perf_counter() - started
    after = _evaluate(model, tokenizer, validation_rows, config)
    model.save_pretrained(output / "trained", safe_serialization=True)
    tokenizer.save_pretrained(output / "trained")
    probes = list(validation_rows[: config["probe_pairs"]])
    window = max(1, len(losses) // 10)
    memory: dict[str, Any] = {"method": "not measured"}
    if device == "mps":
        memory = {
            "method": "torch.mps allocator counters sampled after training; not a device peak",
            "current_allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        }
    record = {
        "status": "complete",
        "requested_device": requested,
        "device": device,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "settings_sha256": digest(settings),
        "seed": settings["seed"],
        "epochs": config["epochs"],
        "learning_rate": config["learning_rate"],
        "max_pair_length": config["max_pair_length"],
        "effective_batch_triples": effective,
        "microbatch_triples": micro,
        "accumulation_steps": effective // micro,
        "optimizer_steps": steps,
        "triples_seen": seen,
        "training_seconds": seconds,
        "triples_per_second": seen / seconds,
        "nonzero_gradients": nonzero_gradients,
        "loss_first_window_mean": math.fsum(losses[:window]) / window,
        "loss_last_window_mean": math.fsum(losses[-window:]) / window,
        "validation_before": before,
        "validation_after": after,
        "checkpoint_bytes": sum(p.stat().st_size for p in (output / "trained").iterdir()),
        "initial_revision": directory_revision(output / "initial"),
        "trained_revision": directory_revision(output / "trained"),
        "memory": memory,
        "provenance": provenance or {},
    }
    write_json(output / "training.json", record)
    write_json(
        output / "probes.json", {"rows": probes, "scores": _probe(model, tokenizer, probes, config)}
    )
    return record


def reload_check(output: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Run in a fresh process: compare probe scores and order after reload."""
    config = settings["training"]
    saved = read_json(output / "probes.json")
    record = read_json(output / "training.json")
    if directory_revision(output / "trained") != record["trained_revision"]:
        raise RankingError("trained checkpoint changed since training")
    model, tokenizer = _load(output / "trained", record["device"])
    scores = _probe(model, tokenizer, saved["rows"], config)
    difference = max(abs(a - b) for a, b in zip(scores, saved["scores"], strict=True))

    def order(values: list[float]) -> list[int]:
        return sorted(range(len(values)), key=lambda i: (-values[i], i))

    result = {
        "max_absolute_difference": difference,
        "tolerance": config["reload_tolerance"],
        "same_rank_order": order(scores) == order(saved["scores"]),
        "probe_count": len(scores),
    }
    result["passed"] = difference <= config["reload_tolerance"] and result["same_rank_order"]
    write_json(output / "reload.json", result)
    if not result["passed"]:
        raise RankingError(f"reload check failed: {result}")
    return result
