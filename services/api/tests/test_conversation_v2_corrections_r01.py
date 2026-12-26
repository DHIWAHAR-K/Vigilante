"""Corrections r01 regression tests: written first, failing on 41b8f73.

Finding 1 — independent calibration and evaluation splits and exclusions.
Finding 2 — backup must protect the data actually consumed.
Finding 3 — guaranteed conflict-window reservation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.conversation import ConversationError
from app.conversation.aggregation import (
    SelectionPolicy,
    aggregate,
    passage_windows,
)
from app.conversation.v2 import authoring, backup, pipeline
from app.conversation.v2.authoring import (
    check_disjoint,
    digests_for_signoff,
    exclusion_inventory,
    synthetic_smoke_cases,
)
from app.conversation.v2.candidate import has_conflict_marker, select_candidate_windows
from app.conversation.v2.runroot import ResearchRun
from app.verification.pairs import normalize
from app.verification.policy import Scored

CAP = SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4)
SINGLE = SelectionPolicy(max_window_sentences=1, max_window_code_points=240, max_candidates=4)
ONE = SelectionPolicy(max_window_sentences=1, max_window_code_points=240, max_candidates=1)


# ---------------------------------------------------------------- Finding 1


def test_prior_conversational_turns_are_in_the_exclusion_inventory() -> None:
    """Corrections r01, finding 1: the inventory must cover the prior
    dev/frozen turn questions, not only the pair suites."""
    inventory = exclusion_inventory()
    turns = json.loads(
        (authoring.BENCHMARK_DIR / "e2e" / "turns.json").read_text(encoding="utf-8")
    )["turns"]
    first_question = normalize(turns[0]["question"])
    assert first_question in inventory["questions"]
    assert turns[0]["id"] in inventory["case_ids"]


def test_claims_matching_prior_questions_refuse() -> None:
    """Corrections r01, finding 1: a claim equal to a prior turn question
    is a collision, even when no prior claim or passage matches."""
    inventory = exclusion_inventory()
    prior_question = next(iter(inventory["questions"]))
    cases = synthetic_smoke_cases()
    from dataclasses import replace

    overlapping = replace(cases[0], claim=prior_question)
    with pytest.raises(ConversationError, match="question"):
        check_disjoint([overlapping], inventory)


def test_missing_turn_source_blocks_real_readiness() -> None:
    """The prior turn set is mandatory; disjointness fails closed."""
    with pytest.raises(ConversationError, match="cannot establish disjointness"):
        exclusion_inventory((Path("/nonexistent/turns.json"),))


def test_calibration_and_test_bundles_are_independent() -> None:
    """Corrections r01, finding 1: separate synthetic bundles with
    separate IDs, families, passages and claims for the two stages."""
    calibration = authoring.synthetic_calibration_cases()
    test = authoring.synthetic_test_cases()
    assert calibration and test
    authoring.check_partitions_disjoint(calibration, test)
    # Neither bundle overlaps prior material.
    inventory = exclusion_inventory()
    check_disjoint(calibration, inventory)
    check_disjoint(test, inventory)
    # Each bundle is balanced and carries mandatory controls.
    for bundle in (calibration, test):
        balances = authoring.label_balances(bundle)
        assert set(balances.values()) == {3}
        assert any(case.mandatory for case in bundle)


def test_partitions_with_shared_material_refuse() -> None:
    from dataclasses import replace

    calibration = authoring.synthetic_calibration_cases()
    test = authoring.synthetic_test_cases()
    with pytest.raises(ConversationError, match="family"):
        authoring.check_partitions_disjoint(
            calibration, [replace(test[0], family=calibration[0].family)]
        )
    with pytest.raises(ConversationError, match="id"):
        authoring.check_partitions_disjoint(
            calibration, [replace(test[0], case_id=calibration[0].case_id)]
        )
    with pytest.raises(ConversationError, match="passage"):
        authoring.check_partitions_disjoint(
            calibration, [replace(test[0], passage=calibration[0].passage)]
        )
    with pytest.raises(ConversationError, match="claim"):
        authoring.check_partitions_disjoint(
            calibration, [replace(test[0], claim=calibration[0].claim)]
        )


def test_stages_load_their_own_bundles(tmp_path: Path) -> None:
    """Corrections r01, finding 1: calibration reads the calibration
    bundle and evaluation reads the test bundle, never the same set."""
    calibration = authoring.synthetic_calibration_cases()
    test = authoring.synthetic_test_cases()
    signoff = {
        "reviewer": "synthetic-rehearsal-owner",
        "approved": True,
        **digests_for_signoff(calibration + test),
    }
    root = tmp_path / "runs"
    destination = tmp_path / "backups"
    scratch = tmp_path / "scratch"
    import os

    saved = {name: os.environ.get(name) for name in pipeline.AUTHORIZATION_ENVS.values()}
    for variable in pipeline.AUTHORIZATION_ENVS.values():
        os.environ[variable] = "1"
    try:
        run = pipeline.freeze(
            root,
            "run-01",
            calibration,
            test,
            signoff,
            backup_destination=destination,
            scratch=scratch,
            manifest=pipeline.synthetic_manifest("run-01", calibration, test),
        )
        calibration_loaded = pipeline._load_cases_for_run(run, "calibration")
        test_loaded = pipeline._load_cases_for_run(run, "evaluation")
        assert [case.case_id for case in calibration_loaded] == [
            case.case_id for case in calibration
        ]
        assert [case.case_id for case in test_loaded] == [case.case_id for case in test]
        assert {case.case_id for case in calibration_loaded}.isdisjoint(
            {case.case_id for case in test_loaded}
        )
    finally:
        for variable, value in saved.items():
            if value is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = value


# ---------------------------------------------------------------- Finding 2


def _full_chain(tmp_path: Path) -> tuple[dict[str, Path], ResearchRun]:
    calibration = authoring.synthetic_calibration_cases()
    test = authoring.synthetic_test_cases()
    signoff = {
        "reviewer": "synthetic-rehearsal-owner",
        "approved": True,
        **digests_for_signoff(calibration + test),
    }
    workspace = {
        "root": tmp_path / "runs",
        "destination": tmp_path / "backups",
        "scratch": tmp_path / "scratch",
    }
    import os

    saved = {name: os.environ.get(name) for name in pipeline.AUTHORIZATION_ENVS.values()}
    for variable in pipeline.AUTHORIZATION_ENVS.values():
        os.environ[variable] = "1"
    try:
        run = pipeline.freeze(
            workspace["root"],
            "run-01",
            calibration,
            test,
            signoff,
            backup_destination=workspace["destination"],
            scratch=workspace["scratch"],
            manifest=pipeline.synthetic_manifest("run-01", calibration, test),
        )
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
    finally:
        for variable, value in saved.items():
            if value is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = value
    return workspace, run


def test_freeze_snapshots_the_consumed_inputs(tmp_path: Path) -> None:
    """Corrections r01, finding 2: the run carries restorable canonical
    inputs and sign-off, bound to the freeze record."""
    workspace, run = _full_chain(tmp_path)
    record = run.require_stage("freeze")
    digests = record["snapshot"]
    snapshot_dir = run.path / "inputs" / "frozen"
    for name in ("calibration.json", "test.json", "signoff.json"):
        assert (snapshot_dir / name).is_file()
        import hashlib

        assert hashlib.sha256((snapshot_dir / name).read_bytes()).hexdigest() == digests[name]
    # The snapshot is byte-identical to the authored material.
    calibration = json.loads((snapshot_dir / "calibration.json").read_text(encoding="utf-8"))
    assert calibration["version"] == "conversation-v2-1"


def test_removed_or_changed_evaluation_turns_refuse_export(tmp_path: Path) -> None:
    """Corrections r01, finding 2: deleting or editing an evaluation row
    after the backup must refuse the export, not shrink it silently."""
    workspace, run = _full_chain(tmp_path)
    turns_path = run.raw_path / "turns.ndjson"
    original = turns_path.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    # Remove one evaluation row.
    evaluation_lines = [line for line in lines if '"evaluation:' in line]
    assert evaluation_lines
    removed = original.replace(evaluation_lines[0], "")
    turns_path.write_text(removed, encoding="utf-8")
    import os

    saved = {name: os.environ.get(name) for name in pipeline.AUTHORIZATION_ENVS.values()}
    for variable in pipeline.AUTHORIZATION_ENVS.values():
        os.environ[variable] = "1"
    try:
        with pytest.raises(ConversationError, match="evaluation turns"):
            pipeline.export_traces(
                workspace["root"],
                "run-01",
                backup_destination=workspace["destination"],
                scratch=workspace["scratch"],
            )
        # A changed row also refuses.
        turns_path.write_text(
            original.replace('"stage":"evaluation"', '"stage":"evaluation "'), encoding="utf-8"
        )
        with pytest.raises(ConversationError):
            pipeline.export_traces(
                workspace["root"],
                "run-01",
                backup_destination=workspace["destination"],
                scratch=workspace["scratch"],
            )
    finally:
        for variable, value in saved.items():
            if value is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = value


def test_receipts_are_bound_to_run_manifest_and_stage(tmp_path: Path) -> None:
    """Corrections r01, finding 2: a receipt swapped from another run,
    stage or manifest refuses."""
    workspace, run = _full_chain(tmp_path)
    receipt = run.receipts_path / "evaluation.json"
    document = json.loads(receipt.read_text(encoding="utf-8"))
    assert document["run_id"] == "run-01"
    assert document["stage"] == "evaluation"
    assert len(document["manifest_sha256"]) == 64
    # A receipt from another run refuses.
    other = dict(document, run_id="other-run")
    receipt.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ConversationError, match="another run"):
        backup.require_receipt(run, "evaluation")
    # A receipt for a different stage refuses.
    receipt.write_text(json.dumps(dict(document, stage="calibration")), encoding="utf-8")
    with pytest.raises(ConversationError, match="malformed"):
        backup.require_receipt(run, "evaluation")
    # A receipt recorded under a different manifest refuses.
    receipt.write_text(json.dumps(dict(document, manifest_sha256="0" * 64)), encoding="utf-8")
    with pytest.raises(ConversationError, match="manifest"):
        backup.require_receipt(run, "evaluation")


def test_run_restores_from_backup_without_source_files(tmp_path: Path) -> None:
    """Corrections r01, finding 2: the backup mirror alone restores the
    consumed snapshot into empty scratch, verified by digest."""
    workspace, run = _full_chain(tmp_path)
    mirror = workspace["destination"] / "run-01"
    scratch = tmp_path / "restore-scratch" / "run-01"
    report = backup.restore(mirror, scratch)
    record = run.require_stage("freeze")
    import hashlib

    for name, digest in record["snapshot"].items():
        restored = scratch / "inputs" / "frozen" / name
        assert restored.is_file()
        assert hashlib.sha256(restored.read_bytes()).hexdigest() == digest
    assert report["file_count"] > 0


# ---------------------------------------------------------------- Finding 3


CROWDED_PASSAGE = (
    "The Karsten Glassworks introduced the Bellin lantern in 1892. "
    "The Karsten foundry cast every frame in bronze. "
    "The Karsten catalogue listed twelve lamp models. "
    "The Karsten warehouse stood beside the river. "
    "A later note says the frames were never lacquered at all."
)


def test_conflict_window_cannot_be_crowded_out() -> None:
    """Corrections r01, finding 3: with cap K and K higher-ranked benign
    hits, a lower-ranked conflict window still gets a reserved slot."""
    claim = "The Karsten Glassworks lacquered every Bellin lantern frame."
    windows = passage_windows(CROWDED_PASSAGE, SINGLE)
    selection = select_candidate_windows(claim, windows, SINGLE)
    assert len(selection.selected) <= SINGLE.max_candidates
    conflicts = [window for window in selection.selected if has_conflict_marker(window.text)]
    assert conflicts, "the conflict window was crowded out of the cap"


def test_conflict_reservation_wins_the_single_slot() -> None:
    """Corrections r01, finding 3: with a cap of one, the conflict window
    takes the reserved slot over a higher-ranked benign hit."""
    claim = "The Karsten Glassworks lacquered every Bellin lantern frame."
    windows = passage_windows(CROWDED_PASSAGE, ONE)
    selection = select_candidate_windows(claim, windows, ONE)
    assert len(selection.selected) == 1
    assert has_conflict_marker(selection.selected[0].text)
    assert "conflict_veto" in selection.roles


def test_no_conflict_control_keeps_priority_first() -> None:
    """Without conflicts, the highest-ranked priority window is kept."""
    passage = (
        "The Karsten Glassworks introduced the Bellin lantern in 1892. "
        "The Karsten foundry cast every frame in bronze. "
        "The Karsten catalogue listed twelve lamp models."
    )
    claim = "The Karsten Glassworks introduced the Bellin lantern."
    windows = passage_windows(passage, ONE)
    selection = select_candidate_windows(claim, windows, ONE)
    assert len(selection.selected) == 1
    assert "1892" in selection.selected[0].text
    assert "priority" in selection.roles


def test_crowded_selection_has_no_duplicates_and_is_stable() -> None:
    claim = "The Karsten Glassworks lacquered every Bellin lantern frame."
    windows = passage_windows(CROWDED_PASSAGE, SINGLE)
    first = select_candidate_windows(claim, windows, SINGLE)
    second = select_candidate_windows(claim, windows, SINGLE)
    ids = [window.text_sha256 for window in first.selected]
    assert len(ids) == len(set(ids))
    assert ids == [window.text_sha256 for window in second.selected]
    assert list(first.roles) == list(second.roles)


def test_contradictory_score_still_vetoes_and_missing_stays_unavailable() -> None:
    """The veto and unavailable semantics are unchanged by the fix."""
    contradicted = Scored((0.0, 8.0, 0.0), None)
    decision = aggregate([contradicted], 1.0, 0.7)
    assert decision.decision == "withheld"
    assert decision.reason == "contradicted_veto"
    fault = Scored(None, reason="synthetic_fault")
    decision = aggregate([fault], 1.0, 0.7)
    assert decision.decision == "unavailable"
