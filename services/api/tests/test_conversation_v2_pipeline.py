"""Guarded v2 stages, receipts, labels, the rehearsal and the CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.conversation import ConversationError
from app.conversation.v2 import cli, pipeline
from app.conversation.v2.authoring import (
    digests_for_signoff,
    synthetic_calibration_cases,
    synthetic_test_cases,
)
from app.conversation.v2.pipeline import AUTHORIZATION_ENVS, synthetic_manifest


def _signoff(cases: list[object]) -> dict[str, object]:
    return {
        "reviewer": "synthetic-rehearsal-owner",
        "approved": True,
        **digests_for_signoff(cases),  # type: ignore[arg-type]
    }


def _bundles() -> tuple[list[object], list[object]]:
    return synthetic_calibration_cases(), synthetic_test_cases()


@pytest.fixture
def authorized(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in AUTHORIZATION_ENVS.values():
        monkeypatch.setenv(variable, "1")


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    return {
        "root": tmp_path / "runs",
        "destination": tmp_path / "backups",
        "scratch": tmp_path / "scratch",
    }


def _freeze(workspace: dict[str, Path], run_id: str = "run-01") -> object:
    calibration, test = _bundles()
    return pipeline.freeze(
        workspace["root"],
        run_id,
        calibration,  # type: ignore[arg-type]
        test,  # type: ignore[arg-type]
        _signoff(calibration + test),
        backup_destination=workspace["destination"],
        scratch=workspace["scratch"],
        manifest=synthetic_manifest(run_id, calibration, test),  # type: ignore[arg-type]
    )


def test_stages_refuse_without_authorization(workspace: dict[str, Path]) -> None:
    calibration, test = _bundles()
    with pytest.raises(ConversationError, match="not authorized"):
        pipeline.freeze(
            workspace["root"],
            "run-01",
            calibration,
            test,
            _signoff(calibration + test),
            backup_destination=workspace["destination"],
            scratch=workspace["scratch"],
            manifest=synthetic_manifest("run-01", calibration, test),
        )


def test_stage_chain_requires_completed_earlier_stages(
    authorized: None, workspace: dict[str, Path]
) -> None:
    _freeze(workspace)
    # Calibration before a completed... it is complete; instead check that
    # evaluation before calibration refuses.
    with pytest.raises(ConversationError):
        pipeline.evaluate(
            workspace["root"],
            "run-01",
            backup_destination=workspace["destination"],
            scratch=workspace["scratch"],
        )
    pipeline.calibrate(
        workspace["root"],
        "run-01",
        backup_destination=workspace["destination"],
        scratch=workspace["scratch"],
    )
    report = pipeline.evaluate(
        workspace["root"],
        "run-01",
        backup_destination=workspace["destination"],
        scratch=workspace["scratch"],
    )
    assert report["summary"]["adoption_claim"] is False
    assert report["summary"]["full_passage_baseline"] == {"status": "comparator_unavailable"}


def test_missing_receipts_block_progression(authorized: None, workspace: dict[str, Path]) -> None:
    _freeze(workspace)
    receipts = workspace["root"] / "run-01" / "receipts" / "freeze.json"
    receipts.unlink()
    with pytest.raises(ConversationError, match="lacks a backup receipt"):
        pipeline.calibrate(
            workspace["root"],
            "run-01",
            backup_destination=workspace["destination"],
            scratch=workspace["scratch"],
        )


def test_real_runs_refuse_inference_in_stage_a(
    authorized: None, workspace: dict[str, Path]
) -> None:
    """A non-synthetic manifest cannot be frozen with the smoke set (the
    real minimum is 40 per label), and a manifest patched after the freeze
    refuses as tampering."""
    calibration, test = _bundles()
    with pytest.raises(ConversationError, match="unbalanced"):
        pipeline.freeze(
            workspace["root"],
            "run-01",
            calibration,
            test,
            _signoff(calibration + test),
            backup_destination=workspace["destination"],
            scratch=workspace["scratch"],
            manifest=pipeline.research_manifest(
                "run-01", calibration, test, _signoff(calibration + test)
            ),
        )
    # A frozen run's manifest patched to claim real status refuses.
    _freeze(workspace)
    from app.conversation.v2.runroot import ResearchRun

    run = ResearchRun.open(workspace["root"], "run-01")
    manifest_path = run.path / "manifest.json"
    import json

    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    document["synthetic"] = False
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ConversationError, match="tampered"):
        run.manifest()


def test_label_import_validations(authorized: None, workspace: dict[str, Path]) -> None:
    _freeze(workspace)
    pipeline.calibrate(
        workspace["root"],
        "run-01",
        backup_destination=workspace["destination"],
        scratch=workspace["scratch"],
    )
    pipeline.evaluate(
        workspace["root"],
        "run-01",
        backup_destination=workspace["destination"],
        scratch=workspace["scratch"],
    )
    pipeline.export_traces(
        workspace["root"],
        "run-01",
        backup_destination=workspace["destination"],
        scratch=workspace["scratch"],
    )
    _calibration, test = _bundles()
    valid = {
        "reviewer": "human-reviewer",
        "labels": [
            {"trace_id": f"trace-evaluation:{case.case_id}", "correct": case.label == "supported"}
            for case in test
        ],
    }
    base = dict(
        root=workspace["root"],
        run_id="run-01",
        backup_destination=workspace["destination"],
        scratch=workspace["scratch"],
    )
    # Unknown trace id.
    with pytest.raises(ConversationError, match="unknown trace"):
        pipeline.import_labels(
            labels={
                "reviewer": "r",
                "labels": [{"trace_id": "trace-evaluation:unknown", "correct": True}],
            },
            **base,
        )
    # Duplicate labels.
    doubled = {
        "reviewer": "r",
        "labels": [
            {"trace_id": f"trace-evaluation:{case.case_id}", "correct": True}
            for case in test + test
        ],
    }
    with pytest.raises(ConversationError, match="twice"):
        pipeline.import_labels(labels=doubled, **base)
    # Non-boolean correctness.
    with pytest.raises(ConversationError, match="boolean"):
        pipeline.import_labels(
            labels={
                "reviewer": "r",
                "labels": [
                    {"trace_id": f"trace-evaluation:{case.case_id}", "correct": "yes"}
                    for case in test
                ],
            },
            **base,
        )
    # Missing labels block conclusions.
    with pytest.raises(ConversationError, match="without labels"):
        pipeline.import_labels(labels={"reviewer": "r", "labels": []}, **base)
    # Missing reviewer.
    with pytest.raises(ConversationError, match="reviewer"):
        pipeline.import_labels(labels={"labels": []}, **base)
    imported = pipeline.import_labels(labels=valid, **base)
    assert imported == {"reviewed": 9, "correct": 3}
    # The labels cover the independent test bundle, not the calibration set.
    assert all(
        case.case_id.startswith("v2-smoke-")
        and case.case_id.rsplit("-", 1)[0]
        not in {"v2-smoke-harbor", "v2-smoke-lantern", "v2-smoke-relay"}
        for case in test
    )


def test_zero_denominators_are_never_passes() -> None:
    """A zero gold-supported denominator is N/A, not a pass."""
    counts = {
        "inputs": 3,
        "gold_supported": 0,
        "approvals": 0,
        "true_approvals": 0,
        "unavailable": 0,
        "false_approvals": 0,
        "non_supported": 3,
    }
    from app.conversation.aggregation import supported_recall

    assert supported_recall(counts) is None


def test_session_isolation_validation_refuses_merges() -> None:
    """Records that keep their assigned session ids refuse cross-session merges."""
    pipeline.validate_session_isolation(
        [
            {"case_id": "v2-smoke-harbor-1", "session_id": "session-a"},
            {"case_id": "v2-smoke-harbor-2", "session_id": "session-a"},
            {"case_id": "v2-smoke-lantern-1", "session_id": "session-b"},
        ]
    )
    # One session spanning two families refuses.
    with pytest.raises(ConversationError, match="session session-a spans multiple families"):
        pipeline.validate_session_isolation(
            [
                {"case_id": "v2-smoke-harbor-1", "session_id": "session-a"},
                {"case_id": "v2-smoke-lantern-1", "session_id": "session-a"},
            ]
        )
    # One family spanning two sessions refuses.
    with pytest.raises(ConversationError, match="family v2-smoke-harbor spans multiple"):
        pipeline.validate_session_isolation(
            [
                {"case_id": "v2-smoke-harbor-1", "session_id": "session-a"},
                {"case_id": "v2-smoke-harbor-2", "session_id": "session-b"},
            ]
        )


def test_session_ids_are_distinct_per_family() -> None:
    from app.conversation.v2.pipeline import _session_for

    harbor = _session_for("v2-smoke-harbor-1")
    lantern = _session_for("v2-smoke-lantern-1")
    relay = _session_for("v2-smoke-relay-1")
    assert len({harbor, lantern, relay}) == 3


def test_preflight_reports_and_refuses(tmp_path: Path) -> None:
    destination = tmp_path / "independent"
    report = pipeline.preflight(tmp_path / "runs", destination)
    assert report["ok"] is True
    assert {check["name"] for check in report["checks"]} >= {
        "run-root-real",
        "run-root-writable",
        "code-revision",
        "exclusion-inventory",
        "backup-destination",
    }
    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path / "runs")
    with pytest.raises(ConversationError):
        pipeline.preflight(linked, destination)


def test_rehearsal_covers_the_chain_and_every_failure_mode(tmp_path: Path) -> None:
    report = pipeline.run_rehearsal(base=tmp_path / "rehearsal")
    for stage in ("freeze", "calibration", "evaluation", "trace-export", "label-import"):
        assert report[stage]["ok"] is True, stage
    assert report["unverifiable-claim-recorded"] is True
    assert report["session-isolation"] is True
    expected_failures = {
        "duplicate-run-id",
        "concurrent-stage-reservation",
        "manifest-tamper",
        "restore-failure",
        "unauthorized-freeze",
        "leakage",
        "partition-overlap",
        "removed-turn",
        "changed-turn",
        "swapped-receipt",
        "missing-labels",
        "unchecked-output",
        "interrupted-run-blocked",
        "interrupted-no-replay",
    }
    assert set(report["failures"]) == expected_failures
    for name, outcome in report["failures"].items():
        assert outcome["refused"] is True, name
    # Corrections r01: the rehearsal restores the consumed snapshot from
    # the backup mirror alone, and both independent bundles ran.
    assert report["restore-from-backup"]["ok"] is True
    assert report["evaluation"]["summary"]["case_count"] == 9


def test_cli_smoke_exits_zero_and_reports() -> None:
    assert cli.main(["smoke"]) == 0


def test_cli_refuses_unauthorized_real_stages(tmp_path: Path) -> None:
    """Real stages without authorization exit 1 with a clear error."""
    import contextlib
    import io

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        assert (
            cli.main(
                [
                    "calibrate",
                    "--run-id",
                    "missing-run",
                    "--root",
                    str(tmp_path / "runs"),
                    "--backup-destination",
                    str(tmp_path / "backup"),
                ]
            )
            == 1
        )
    assert "not authorized" in stderr.getvalue()


def test_cli_freeze_requires_explicit_inputs(tmp_path: Path) -> None:
    import contextlib
    import io

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        assert (
            cli.main(
                [
                    "freeze",
                    "--root",
                    str(tmp_path / "runs"),
                    "--backup-destination",
                    str(tmp_path / "backup"),
                ]
            )
            == 1
        )
    assert "explicit stage" in stderr.getvalue()
