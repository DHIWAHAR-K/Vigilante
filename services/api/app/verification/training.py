"""One-epoch fine-tuning of a separate copy of the stock checkpoint."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.neural_ranking.torch_backend import synchronize
from app.verification import LABELS, VerificationError
from app.verification.pairs import Pair
from app.verification.torch_model import TorchNliModel


def _step(model: TorchNliModel, optimizer: Any, batch: Sequence[Pair]) -> float:
    torch = model.torch
    # ``columns[i]`` is the logit column of LABELS[i] in this checkpoint.
    targets = torch.tensor(
        [model.columns[LABELS.index(str(pair.label))] for pair in batch], device=model.device
    )
    optimizer.zero_grad()
    logits = model.model(**model.encode(batch)).logits
    loss = torch.nn.functional.cross_entropy(logits, targets)
    if not math.isfinite(float(loss.item())):
        raise VerificationError("training loss is not finite")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.model.parameters(), float("inf"))
    if not math.isfinite(float(norm.item())):
        raise VerificationError("gradient norm is not finite")
    optimizer.step()
    synchronize(model.device)
    return float(loss.item())


def overfit_smoke(
    model: TorchNliModel, pairs: Sequence[Pair], learning_rate: float, steps: int = 30
) -> dict[str, float]:
    """Check that the loss falls on a disposable model and a tiny batch."""
    model.torch.manual_seed(42)
    model.model.train()
    optimizer = model.torch.optim.AdamW(model.model.parameters(), lr=learning_rate)
    batch = [p for p in pairs if model.token_length(p) <= model.max_length][:16]
    losses = [_step(model, optimizer, batch) for _ in range(steps)]
    if not losses[-1] < losses[0]:
        raise VerificationError("overfit smoke test did not reduce the loss")
    return {"first_loss": losses[0], "last_loss": losses[-1], "steps": steps}


def fine_tune(
    model: TorchNliModel,
    pairs: Sequence[Pair],
    output: Path,
    *,
    learning_rate: float,
    batch_size: int,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    """Train in place on a freshly loaded copy and save it to ``output``."""
    if output.exists():
        raise VerificationError(f"refusing to overwrite an existing checkpoint at {output}")
    torch = model.torch
    torch.manual_seed(seed)
    fitting = [p for p in pairs if model.token_length(p) <= model.max_length]
    if not fitting:
        raise VerificationError("no training pair fits the maximum length")
    model.model.train()
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=learning_rate)
    rng = random.Random(seed)
    losses: list[float] = []
    step_seconds: list[float] = []
    peak_driver = 0
    started = time.perf_counter()
    for _ in range(epochs):
        order = list(fitting)
        rng.shuffle(order)
        for offset in range(0, len(order), batch_size):
            before = time.perf_counter()
            losses.append(_step(model, optimizer, order[offset : offset + batch_size]))
            step_seconds.append(time.perf_counter() - before)
            if model.device == "mps":
                peak_driver = max(peak_driver, int(torch.mps.driver_allocated_memory()))
    elapsed = time.perf_counter() - started
    model.model.eval()
    model.model.save_pretrained(output, safe_serialization=True)
    model.tokenizer.save_pretrained(output)
    window = max(1, len(losses) // 10)
    ordered = sorted(step_seconds)
    return {
        "device": model.device,
        "dtype": "float32",
        "input_pairs": len(pairs),
        "overlength_filtered": len(pairs) - len(fitting),
        "trained_pairs": len(fitting),
        "epochs": epochs,
        "steps": len(losses),
        "microbatch": batch_size,
        "gradient_accumulation": 1,
        "learning_rate": learning_rate,
        "seed": seed,
        "first_window_loss": sum(losses[:window]) / window,
        "last_window_loss": sum(losses[-window:]) / window,
        "median_step_seconds": ordered[len(ordered) // 2],
        "pairs_per_second": len(fitting) * epochs / elapsed,
        "seconds": elapsed,
        "peak_driver_allocated_bytes": peak_driver or None,
        "memory_method": "max of torch.mps.driver_allocated_memory sampled after each step"
        if peak_driver
        else "not measured on this device",
    }
