"""Calibration, held-out and serving must describe the same checkpoint and policy.

Everything here is synthetic and stays under ``tmp_path``. The fake model only
reaches the adoption loader through an injected test loader.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from app.neural_ranking import RankingError
from app.neural_ranking.torch_backend import directory_revision
from app.verification import LABELS, VerificationError, experiment
from app.verification.adoption import AdoptedPolicy
from app.verification.pairs import Pair
from app.verification.policy import Scored
from app.verification.prepare import write_pairs
from app.verification.service import VerifierRuntime, load_adopted

LOGITS = {
    label: Scored(tuple(6.0 if other == label else 0.0 for other in LABELS)) for label in LABELS
}


class DirectoryModel:
    """Fake model whose identity is the content of its directory."""

    device = "cpu"

    def __init__(
        self, directory: Path, truth: dict[str, str], wrong: frozenset[str] = frozenset()
    ) -> None:
        self.version = directory_revision(directory)
        self._truth = truth
        self._wrong = wrong

    def score(self, pairs: Sequence[Pair]) -> list[Scored]:
        return [
            LOGITS["insufficient" if pair.claim in self._wrong else self._truth[pair.claim]]
            for pair in pairs
        ]


class Run:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.reports = root / "reports"
        self.prepared = root / "prepared"
        self.stock = root / "stock"
        self.tuned = root / "finetuned"
        self.settings = root / "settings.json"
        self.stock_errors: frozenset[str] = frozenset()
        shutil.copy(experiment.SETTINGS_PATH, self.settings)
        for directory, content in ((self.stock, "stock"), (self.tuned, "tuned")):
            directory.mkdir()
            (directory / "weights").write_text(content)

        probes = experiment.case_pairs(experiment.load_cases(experiment.PROBES))
        challenge = experiment.case_pairs(experiment.load_cases(experiment.CHALLENGE))
        self.truth = {p.claim: str(p.label) for p in [*probes, *challenge]}
        for split in experiment.SPLITS:
            pairs = [
                Pair(
                    f"{split}-{i}",
                    "passage",
                    f"{split} claim {i}",
                    LABELS[i % 3],
                    f"{split}-g{i}",
                )
                for i in range(120)
            ]
            self.truth.update({p.claim: str(p.label) for p in pairs})
            write_pairs(self.prepared / f"{split}.jsonl", pairs)

        for name, value in {
            "PREPARED": self.prepared,
            "REPORTS": self.reports,
            "CHECKPOINT": self.tuned,
            "CALIBRATION": root / "calibration.json",
            "MANIFEST": root / "run-manifest.json",
            "HELD_OUT_LOCK": root / "heldout.lock",
            "ADOPTION": root / "adoption.json",
            "SETTINGS_PATH": self.settings,
            "load_settings": lambda: json.loads(self.settings.read_text()),
            "artifact_dir": lambda _name: self.stock,
            "resolve_device": lambda _device: "cpu",
            "environment": lambda _device: {},
            "_model": lambda directory, _device: DirectoryModel(
                directory,
                self.truth,
                self.stock_errors if directory == self.stock else frozenset(),
            ),
        }.items():
            monkeypatch.setattr(experiment, name, value)
        monkeypatch.setattr(experiment.subprocess, "run", self.fresh_process)
        self.fresh_revision: str | None = None
        self.train()

    def train(self) -> None:
        """What ``train`` records, without the optional training dependencies."""
        model = DirectoryModel(self.tuned, self.truth)
        experiment.write_json(
            self.reports / "probe-scores-trained.json",
            {"checkpoint_revision": model.version, "probes": experiment._probe_rows(model)},
        )
        experiment.record_training({})

    def fresh_process(self, command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        result = experiment.probe_scores(self.tuned, "cpu")
        if self.fresh_revision:
            result["checkpoint_revision"] = self.fresh_revision
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(result))

    def ready(self) -> None:
        experiment.reload_check("cpu")
        experiment.calibrate("cpu")

    def held_out(self) -> dict[str, Any]:
        return experiment.evaluate_models("cpu", True, experiment.MANIFEST)

    def load(self) -> None:
        def loader(policy: AdoptedPolicy, _device: str) -> DirectoryModel:
            return DirectoryModel(policy.checkpoint, self.truth)

        load_adopted(experiment.ADOPTION, loader=loader)

    def edit(self, path: Path, change: Callable[[dict[str, Any]], object]) -> None:
        document = json.loads(path.read_text())
        change(document)
        path.write_text(json.dumps(document))


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    return Run(tmp_path, monkeypatch)


def test_positive_control_adopts_and_loads(run: Run) -> None:
    run.ready()
    experiment.freeze()
    report = run.held_out()
    assert report["adoption"]["adopted"], report["adoption"]["reasons"]
    run.load()


def test_positive_control_for_the_finetuned_choice(run: Run) -> None:
    run.stock_errors = frozenset({"selection claim 0"})
    run.ready()
    experiment.freeze()
    report = run.held_out()
    assert report["adoption"]["adopted"] and report["adoption"]["chosen"] == "finetuned"
    run.load()


def test_inconsistent_choice_is_refused_even_with_a_matching_receipt(run: Run) -> None:
    run.ready()
    run.edit(experiment.CALIBRATION, lambda d: d.update(chosen="finetuned"))
    experiment.write_json(
        run.reports / "calibration-receipt.json",
        {"sha256": experiment.file_sha256(experiment.CALIBRATION)},
    )
    with pytest.raises(VerificationError, match="chosen checkpoint"):
        experiment.freeze()


def _drift(run: Run, scenario: str) -> None:
    calibration, reload = experiment.CALIBRATION, run.reports / "reload.json"
    if scenario == "model replaced":
        (run.tuned / "weights").write_text("replacement")
    elif scenario == "stock replaced":
        (run.stock / "weights").write_text("replacement")
    elif scenario == "reload missing":
        reload.unlink()
    elif scenario == "reload failed":
        run.edit(reload, lambda d: d.update(passed=False))
    elif scenario == "reload stale":
        run.edit(reload, lambda d: d.update(checkpoint_revision="older"))
    elif scenario == "split stale":
        with (run.prepared / "calibration.jsonl").open("a") as handle:
            handle.write("\n")
    elif scenario == "settings stale":
        run.settings.write_text(run.settings.read_text() + "\n")
    elif scenario == "max length altered":
        run.edit(run.settings, lambda d: d["training"].update(max_length=128))
    elif scenario == "chosen inconsistent":
        run.edit(calibration, lambda d: d.update(chosen="finetuned"))
    elif scenario == "temperature altered":
        run.edit(calibration, lambda d: d["models"]["stock"].update(temperature=2.0))
    elif scenario == "threshold altered":
        run.edit(calibration, lambda d: d["models"]["stock"].update(threshold=0.55))


SCENARIOS = (
    "model replaced",
    "stock replaced",
    "reload missing",
    "reload failed",
    "reload stale",
    "split stale",
    "settings stale",
    "max length altered",
    "chosen inconsistent",
    "temperature altered",
    "threshold altered",
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_drift_is_refused_before_freeze(run: Run, scenario: str) -> None:
    run.ready()
    _drift(run, scenario)
    with pytest.raises((VerificationError, RankingError)):
        experiment.freeze()
    assert not experiment.MANIFEST.exists()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_drift_after_freeze_keeps_the_one_shot_marker(run: Run, scenario: str) -> None:
    run.ready()
    experiment.freeze()
    _drift(run, scenario)
    with pytest.raises((VerificationError, RankingError)):
        run.held_out()
    assert not experiment.HELD_OUT_LOCK.exists()


def test_missing_manifest_keeps_the_marker(run: Run) -> None:
    run.ready()
    with pytest.raises(VerificationError, match="manifest is missing"):
        run.held_out()
    assert not experiment.HELD_OUT_LOCK.exists()


def test_failed_reload_leaves_no_earlier_pass(run: Run) -> None:
    run.ready()
    run.fresh_revision = "another-checkpoint"
    with pytest.raises(VerificationError, match="different checkpoint"):
        experiment.reload_check("cpu")
    with pytest.raises(VerificationError, match=r"reload\.json"):
        experiment.freeze()


def test_completed_run_cannot_be_changed(run: Run) -> None:
    run.ready()
    experiment.freeze()
    run.held_out()
    adopted = experiment.ADOPTION.read_bytes()
    for stage in (
        experiment.prepare,
        lambda: experiment.train("cpu"),
        lambda: experiment.reload_check("cpu"),
        lambda: experiment.calibrate("cpu"),
        experiment.freeze,
        run.held_out,
    ):
        with pytest.raises(VerificationError, match="already"):
            stage()
    assert experiment.ADOPTION.read_bytes() == adopted
    run.load()


def test_failed_mandatory_challenge_is_never_served(run: Run) -> None:
    case = next(
        c for c in experiment.load_cases(experiment.CHALLENGE) if c.get("mandatory_wrong_date")
    )
    run.truth[case["claim"]] = "supported"
    run.ready()
    experiment.freeze()
    report = run.held_out()
    assert not report["adoption"]["adopted"]
    assert "mandatory_wrong_date_approved" in report["adoption"]["reasons"]
    with pytest.raises(VerificationError, match="not adopted"):
        run.load()
    # Flipping the flag alone does not unlock it.
    run.edit(experiment.ADOPTION, lambda d: d.update(adopted=True, reasons=[]))
    with pytest.raises(VerificationError, match="disagrees"):
        run.load()


def _record(**changes: object) -> Callable[[Run], None]:
    return lambda run: run.edit(experiment.ADOPTION, lambda d: d.update(changes))


@pytest.mark.parametrize(
    "tamper",
    [
        _record(temperature=2.0),
        _record(threshold=0.55),
        _record(max_length=128),
        _record(chosen="finetuned"),
        _record(model_version="other"),
        _record(policy_version="verification-policy-0"),
        _record(manifest_sha256="0" * 64),
        _record(report_sha256="0" * 64),
        lambda run: experiment.MANIFEST.unlink(),
        lambda run: experiment.HELD_OUT_LOCK.unlink(),
        lambda run: experiment.CALIBRATION.unlink(),
        lambda run: run.edit(experiment.CALIBRATION, lambda d: d.update(device="edited")),
        lambda run: run.edit(experiment.MANIFEST, lambda d: d["values"].update(max_length=128)),
        lambda run: (run.stock / "weights").write_text("replacement"),
    ],
)
def test_serving_refuses_inconsistent_adoption(
    run: Run, tamper: Callable[[Run], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    run.ready()
    experiment.freeze()
    run.held_out()
    run.load()
    tamper(run)
    with pytest.raises((VerificationError, RankingError)):
        run.load()
    monkeypatch.setenv("VIGILANTE_VERIFIER_ENABLED", "1")
    monkeypatch.setenv("VIGILANTE_VERIFIER_ADOPTION", str(experiment.ADOPTION))
    assert VerifierRuntime.from_env().approved is None


def test_serving_does_not_need_training_data(run: Run) -> None:
    run.ready()
    experiment.freeze()
    run.held_out()
    shutil.rmtree(run.prepared)
    run.load()
