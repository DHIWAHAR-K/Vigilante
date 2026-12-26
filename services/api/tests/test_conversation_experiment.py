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
    """With the default fake the full-passage baseline is infeasible, so the
    corrected gate refuses adoption instead of comparing against a disabled
    comparator (corrections r01, finding 1)."""
    report = experiment.calibrate("cpu")
    assert report["chosen"] is not None
    chosen = report["chosen"]
    assert chosen["threshold"] is not None
    assert chosen["gate_counts"]["false_approvals"] == 0
    assert report["comparators"]["full_passage"]["available"] is False
    assert Path(redirected["CALIBRATION_REPORT"]).is_file()

    manifest = experiment.freeze()
    assert manifest["policy"] == chosen["policy"]
    assert manifest["comparators"]["full_passage"]["available"] is False
    assert Path(redirected["LOCK"]).is_file()

    outcome = experiment.eval_test("cpu")
    assert outcome["adopted"] is False
    assert "full_passage_baseline_unavailable" in outcome["reasons"]
    assert outcome["counts"]["window_policy"]["false_approvals"] == 0
    assert outcome["supported_recall"]["window_policy"] == 1.0
    # The baseline was never measured: no zero-approval counts are reported.
    assert outcome["counts"]["full_passage"]["status"] == "comparator_unavailable"
    assert outcome["supported_recall"]["full_passage"] is None
    assert outcome["mandatory"]["approved"] == []
    assert not Path(redirected["ADOPTION"]).exists()


def test_measured_baseline_comparison_allows_adoption(
    redirected: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A feasible baseline is measured at its frozen threshold and adoption
    can proceed on a genuine recall improvement (corrections r01)."""

    class FeasibleBaselineModel(FakeModel):
        """Full passage approves most gold-supported pairs; windows do better."""

        def score(self, pairs: list[Pair]) -> list[Scored]:
            results: list[Scored] = []
            for pair in pairs:
                if len(pair.passage) > 300:
                    suffix = pair.pair_id.rsplit("-", 1)[-1]
                    label = {"s": "supported", "c": "contradicted", "i": "insufficient"}[suffix]
                    if label == "supported" and _weak_case(pair.pair_id):
                        label = "insufficient"
                    results.append(
                        Scored(tuple(6.0 if other == label else 0.0 for other in LABELS))
                    )
                else:
                    results.extend([super().score([pair])[0]])
            return results

    monkeypatch.setattr(experiment, "_model", lambda policy, device: FeasibleBaselineModel())
    report = experiment.calibrate("cpu")
    assert report["comparators"]["full_passage"]["available"] is True
    assert report["comparators"]["full_passage"]["threshold"] is not None
    assert report["comparators"]["full_passage"]["supported_recall"] is not None

    manifest = experiment.freeze()
    assert manifest["comparators"]["full_passage"]["threshold"] is not None

    outcome = experiment.eval_test("cpu")
    assert outcome["adopted"] is True
    assert outcome["reasons"] == []
    # The baseline is measured, not disabled: it approves and misses support.
    assert outcome["counts"]["full_passage"]["approvals"] > 0
    assert outcome["supported_recall"]["full_passage"] is not None
    assert (
        outcome["supported_recall"]["full_passage"] < outcome["supported_recall"]["window_policy"]
    )
    assert Path(redirected["ADOPTION"]).is_file()


def test_baseline_winning_comparison_refuses_adoption(
    redirected: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the full-passage baseline wins, no window policy is adopted and
    baselines never become the deployable selection (corrections r01)."""

    class StrongBaselineModel(FakeModel):
        """Full passage resolves every label; windows miss some support."""

        def score(self, pairs: list[Pair]) -> list[Scored]:
            results: list[Scored] = []
            for pair in pairs:
                if len(pair.passage) > 300:
                    suffix = pair.pair_id.rsplit("-", 1)[-1]
                    label = {"s": "supported", "c": "contradicted", "i": "insufficient"}[suffix]
                    results.append(
                        Scored(tuple(6.0 if other == label else 0.0 for other in LABELS))
                    )
                else:
                    suffix = pair.pair_id.rsplit("-", 1)[-1]
                    label = {"s": "supported", "c": "contradicted", "i": "insufficient"}[suffix]
                    if label == "supported" and _weak_case(pair.pair_id):
                        label = "insufficient"
                    results.append(
                        Scored(tuple(6.0 if other == label else 0.0 for other in LABELS))
                    )
            return results

    monkeypatch.setattr(experiment, "_model", lambda policy, device: StrongBaselineModel())
    report = experiment.calibrate("cpu")
    assert report["chosen"] is not None
    assert report["chosen"]["strategy"] not in ("full_passage", "single_sentence")
    assert report["comparators"]["full_passage"]["supported_recall"] == 1.0

    experiment.freeze()
    outcome = experiment.eval_test("cpu")
    assert outcome["adopted"] is False
    assert "supported_recall_not_improved_over_full_passage" in outcome["reasons"]
    assert outcome["counts"]["full_passage"]["approvals"] > 0
    assert not Path(redirected["ADOPTION"]).exists()


def test_calibration_report_has_no_disabled_baseline_counts(
    redirected: dict[str, Path],
) -> None:
    """No arm is evaluated with the support gate disabled (threshold None)."""
    report = experiment.calibrate("cpu")
    for entry in report["comparison"].values():
        assert "full_passage_supported_recall" not in entry
    assert set(report["comparators"]) == {"full_passage", "single_sentence"}


def _weak_case(case_id: str) -> bool:
    """Deterministic weak subset of gold-supported cases (about one eighth)."""
    import hashlib

    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    return digest[0] % 8 == 0


def test_freeze_never_overwrites_an_existing_manifest(redirected: dict[str, Path]) -> None:
    """Corrections r02, finding 2: a changed calibration must refuse the
    freeze without touching the existing manifest bytes."""
    import json as json_module

    experiment.calibrate("cpu")
    experiment.freeze()
    before = experiment.MANIFEST.read_bytes()
    lock_before = experiment.LOCK.read_bytes()
    # Drift the calibration report; freeze must refuse, not overwrite.
    report = json_module.loads(experiment.CALIBRATION_REPORT.read_text(encoding="utf-8"))
    report["chosen"]["threshold"] = 0.9
    experiment.CALIBRATION_REPORT.write_text(json_module.dumps(report), encoding="utf-8")
    with pytest.raises(ConversationError):
        experiment.freeze()
    assert experiment.MANIFEST.read_bytes() == before
    assert experiment.LOCK.read_bytes() == lock_before


def test_repeated_freeze_attempts_leave_evidence_identical(
    redirected: dict[str, Path],
) -> None:
    experiment.calibrate("cpu")
    experiment.freeze()
    before = experiment.MANIFEST.read_bytes()
    lock_before = experiment.LOCK.read_bytes()
    with pytest.raises(ConversationError):
        experiment.freeze()
    assert experiment.MANIFEST.read_bytes() == before
    assert experiment.LOCK.read_bytes() == lock_before


def _run_concurrently(callable_: Any) -> tuple[list[Any], list[str]]:
    import threading

    outcomes: list[Any] = []
    errors: list[str] = []

    def attempt() -> None:
        try:
            outcomes.append(callable_())
        except ConversationError as error:
            errors.append(str(error))

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outcomes, errors


def test_concurrent_freeze_attempts_allow_exactly_one(
    redirected: dict[str, Path],
) -> None:
    """Corrections r02, finding 2: run creation is exclusive; overlapping
    attempts cannot both write the manifest and lock."""
    experiment.calibrate("cpu")
    outcomes, errors = _run_concurrently(experiment.freeze)
    assert len(outcomes) == 1
    assert len(errors) == 1
    assert experiment.LOCK.read_text(encoding="utf-8").strip() == experiment.file_sha256(
        experiment.MANIFEST
    )


def test_concurrent_scoring_attempts_allow_exactly_one(
    redirected: dict[str, Path],
) -> None:
    """The single-use scoring claim is atomic; overlapping eval attempts
    cannot both score the held-out split."""
    experiment.calibrate("cpu")
    experiment.freeze()
    outcomes, errors = _run_concurrently(lambda: experiment.eval_test("cpu"))
    assert len(outcomes) == 1
    assert len(errors) == 1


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
