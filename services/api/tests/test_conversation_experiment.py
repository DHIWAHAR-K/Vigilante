"""Offline experiment plumbing: calibrate, freeze and the single test run.

Uses a fake verifier keyed by case ID suffix so no model, no optional
dependency and no network are needed. All outputs are redirected to a
temporary data root.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import app.conversation.experiment as experiment
from app.conversation import ConversationError
from app.conversation.longcontext import load_cases
from app.verification import LABELS
from app.verification.pairs import Pair
from app.verification.policy import Scored


@dataclass(frozen=True)
class FakeVerifierPolicy:
    checkpoint: Path
    model_version: str = "fake-test-only"
    temperature: float = 1.0
    max_length: int = 256


class FakeModel:
    """Mimics the long-passage limitation: full passages read as insufficient,
    windows resolve by gold label keyed on the case ID suffix."""

    version = "fake-test-only"

    def score(self, pairs: list[Pair]) -> list[Scored]:
        results = []
        for pair in pairs:
            if len(pair.passage) > 300:
                results.append(
                    Scored(tuple(6.0 if other == "insufficient" else 0.0 for other in LABELS))
                )
                continue
            suffix = pair.pair_id.rsplit("-", 1)[-1]
            label = {"s": "supported", "c": "contradicted", "i": "insufficient"}[suffix]
            results.append(Scored(tuple(6.0 if other == label else 0.0 for other in LABELS)))
        return results


@pytest.fixture()
def redirected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    paths = {
        "CALIBRATION_REPORT": tmp_path / "calibration-report.json",
        "MANIFEST": tmp_path / "run-manifest.json",
        "LOCK": tmp_path / "heldout.lock",
        "SCORED_LOCK": tmp_path / "scored.lock",
        "TEST_REPORT": tmp_path / "reports" / "evaluation-test.json",
        "ADOPTION": tmp_path / "adoption.json",
    }
    for name, path in paths.items():
        monkeypatch.setattr(experiment, name, path)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "weights.safetensors").write_bytes(b"stub")

    monkeypatch.setattr(experiment, "_verifier_policy", lambda: FakeVerifierPolicy(checkpoint))
    monkeypatch.setattr(experiment, "_model", lambda policy, device: FakeModel())
    return paths


def test_full_flow_calibrate_freeze_and_single_test(redirected: dict[str, Path]) -> None:
    report = experiment.calibrate("cpu")
    assert report["chosen"] is not None
    chosen = report["chosen"]
    assert chosen["threshold"] is not None
    assert chosen["gate_counts"]["false_approvals"] == 0
    assert Path(redirected["CALIBRATION_REPORT"]).is_file()

    manifest = experiment.freeze()
    assert manifest["policy"] == chosen["policy"]
    assert Path(redirected["LOCK"]).is_file()

    outcome = experiment.eval_test("cpu")
    assert outcome["adopted"] is True
    assert outcome["reasons"] == []
    assert outcome["counts"]["window_policy"]["false_approvals"] == 0
    assert outcome["supported_recall"]["window_policy"] == 1.0
    assert outcome["supported_recall"]["full_passage"] is not None
    assert outcome["mandatory"]["approved"] == []
    assert Path(redirected["ADOPTION"]).is_file()


def test_second_test_run_is_refused(redirected: dict[str, Path]) -> None:
    experiment.calibrate("cpu")
    experiment.freeze()
    experiment.eval_test("cpu")
    with pytest.raises(ConversationError):
        experiment.eval_test("cpu")


def test_freeze_refuses_without_calibration(redirected: dict[str, Path]) -> None:
    with pytest.raises(ConversationError):
        experiment.freeze()


def test_test_run_refuses_without_freeze(redirected: dict[str, Path]) -> None:
    with pytest.raises(ConversationError):
        experiment.eval_test("cpu")


def test_changed_frozen_inputs_refuse_the_test_run(
    redirected: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment.calibrate("cpu")
    experiment.freeze()
    original = experiment.frozen_inputs

    def drifted(checkpoint: Path) -> dict[str, Any]:
        return {**original(checkpoint), "test_sha256": "0" * 64}

    monkeypatch.setattr(experiment, "frozen_inputs", drifted)
    with pytest.raises(ConversationError):
        experiment.eval_test("cpu")


def test_no_feasible_policy_freezes_the_research_honestly(
    redirected: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    class AlwaysInsufficient(FakeModel):
        def score(self, pairs: list[Pair]) -> list[Scored]:
            return [
                Scored(tuple(6.0 if other == "insufficient" else 0.0 for other in LABELS))
                for _ in pairs
            ]

    monkeypatch.setattr(experiment, "_model", lambda policy, device: AlwaysInsufficient())
    report = experiment.calibrate("cpu")
    assert report["chosen"] is None
    assert report["reason"] == "no_feasible_calibration_policy"
    with pytest.raises(ConversationError):
        experiment.freeze()
    assert not Path(redirected["LOCK"]).exists()


def test_calibration_scores_every_case_once_per_strategy_input(
    redirected: dict[str, Path],
) -> None:
    # The split scoring covers full passages and windows for all cases.
    model = FakeModel()
    from app.conversation.aggregation import SelectionPolicy
    from app.conversation.experiment import SplitScores

    scores = SplitScores(load_cases("calibration"))
    scores.score(model, experiment._settings())
    assert len(scores.full) == 120
    assert len(scores.windows) == 120
    assert all(len(windows) <= 12 for windows in scores.windows)
    widest = SelectionPolicy(max_window_sentences=3, max_candidates=12)
    assert widest.max_candidates == 12
