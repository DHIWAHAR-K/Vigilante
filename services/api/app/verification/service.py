"""Process-wide verifier runtime for ``POST /v1/verify``.

Disabled unless ``VIGILANTE_VERIFIER_ENABLED=1`` and an adoption record from the
single held-out run says the checkpoint passed. Anything else fails closed.
Inference runs on one worker thread with a bounded queue.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.verification import VerificationError
from app.verification.adoption import AdoptedPolicy, validate_adoption
from app.verification.models import NliModel
from app.verification.pairs import Pair
from app.verification.policy import Scored
from app.verification.settings import load_settings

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


def _torch_model(policy: AdoptedPolicy, device: str) -> NliModel:
    from app.neural_ranking.torch_backend import resolve_device
    from app.verification.torch_model import TorchNliModel

    return TorchNliModel(policy.checkpoint, resolve_device(device), policy.max_length)


def load_adopted(
    path: Path,
    device: str = "auto",
    loader: Callable[[AdoptedPolicy, str], NliModel] = _torch_model,
) -> ApprovedModel:
    """Load only the exact checkpoint and policy that the frozen run evaluated."""
    policy = validate_adoption(path)
    model = loader(policy, device)
    if model.version != policy.model_version:
        raise VerificationError("the checkpoint on disk differs from the adopted one")
    return ApprovedModel(model, policy.temperature, policy.threshold)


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
        except Exception:
            # Any load failure fails closed. Details stay local; clients only
            # learn that it is unavailable.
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
