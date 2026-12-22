"""Process-wide verifier runtime for ``POST /v1/verify``.

Disabled unless ``VIGILANTE_VERIFIER_ENABLED=1`` and an adoption record from the
single held-out run says the checkpoint passed. Anything else fails closed.
Inference runs on one worker thread with a bounded queue.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.verification import POLICY_VERSION, VerificationError
from app.verification.models import NliModel
from app.verification.pairs import Pair
from app.verification.policy import Scored
from app.verification.settings import load_settings, read_json

ENABLED_ENV = "VIGILANTE_VERIFIER_ENABLED"
ADOPTION_ENV = "VIGILANTE_VERIFIER_ADOPTION"


class VerifierUnavailable(Exception):
    """No approved checkpoint can serve requests in this process."""


class VerifierBusy(Exception):
    """The bounded queue is full."""


@dataclass(frozen=True)
class ApprovedModel:
    model: NliModel
    temperature: float
    threshold: float


def load_adopted(path: Path, device: str = "auto") -> ApprovedModel:
    """Load only the exact checkpoint that the adoption record names."""
    from app.neural_ranking.torch_backend import resolve_device
    from app.verification.torch_model import TorchNliModel

    record = read_json(path)
    threshold, temperature = record.get("threshold"), record.get("temperature")
    if record.get("adopted") is not True or record.get("policy_version") != POLICY_VERSION:
        raise VerificationError("the checkpoint is not adopted under the current policy")
    if not isinstance(threshold, float) or not 0.5 <= threshold <= 0.99:
        raise VerificationError("the adoption record has no valid support threshold")
    if not isinstance(temperature, float) or not math.isfinite(temperature) or temperature <= 0:
        raise VerificationError("the adoption record has no valid temperature")
    model = TorchNliModel(
        Path(record["checkpoint"]), resolve_device(device), int(record["max_length"])
    )
    if model.version != record.get("model_version"):
        raise VerificationError("the checkpoint on disk differs from the adopted one")
    return ApprovedModel(model, temperature, threshold)


class VerifierRuntime:
    def __init__(self, approved: ApprovedModel | None = None) -> None:
        limits: dict[str, Any] = load_settings()["service"]
        self.approved = approved
        self.deadline_seconds = float(limits["deadline_seconds"])
        self.max_body_bytes = int(limits["max_body_bytes"])
        self._capacity = int(limits["max_concurrency"]) + int(limits["max_queued"])
        self._executor = ThreadPoolExecutor(
            max_workers=int(limits["max_concurrency"]), thread_name_prefix="verifier"
        )
        self._lock = threading.Lock()
        self._pending = 0

    @classmethod
    def from_env(cls) -> VerifierRuntime:
        path = os.environ.get(ADOPTION_ENV)
        if os.environ.get(ENABLED_ENV) != "1" or not path:
            return cls()
        try:
            return cls(load_adopted(Path(path)))
        except (VerificationError, RankingError, OSError, KeyError, ValueError, TypeError):
            # Details stay local; clients only learn that it is unavailable.
            return cls()

    def require_ready(self) -> ApprovedModel:
        if self.approved is None:
            raise VerifierUnavailable()
        return self.approved

    async def score(self, pairs: Sequence[Pair], timeout: float) -> list[Scored]:
        """Score off the event loop; a timeout never yields a partial verdict."""
        approved = self.require_ready()
        with self._lock:
            if self._pending >= self._capacity:
                raise VerifierBusy()
            self._pending += 1
        future: Future[list[Scored]] = self._executor.submit(approved.model.score, pairs)
        future.add_done_callback(self._release)
        return await asyncio.wait_for(asyncio.wrap_future(future), timeout=max(timeout, 0.0))

    def _release(self, _future: Future[list[Scored]]) -> None:
        with self._lock:
            self._pending -= 1
