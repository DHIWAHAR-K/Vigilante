"""Run-root reservation, stage locks and durable records."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.conversation import ConversationError
from app.conversation.v2 import runroot
from app.conversation.v2.runroot import ResearchRun


def _manifest(run_id: str = "run-01") -> dict[str, object]:
    return {
        "run_id": run_id,
        "suite_version": "conversation-v2-1",
        "split": "calibration",
        "inputs": [{"name": "cases", "sha256": "a" * 64}],
        "labels_sha256": "b" * 64,
        "code_revision": "c" * 40,
        "generator_revision": "synthetic-test-only",
        "verifier_revision": "synthetic-test-only",
        "verifier_temperature": 1.0,
        "settings_sha256": "d" * 64,
        "prompts_sha256": "e" * 64,
        "seed": 0,
        "environment": {"python": "3.12"},
        "dependencies_sha256": "f" * 64,
        "synthetic": True,
    }


def test_run_ids_are_validated(tmp_path: Path) -> None:
    for bad in ("../escape", "UPPER", "run_1", "", "a" * 65, "run/x"):
        with pytest.raises(ConversationError):
            runroot.validate_run_id(bad)
    runroot.validate_run_id("run-01")


def test_create_open_and_manifest_roundtrip(tmp_path: Path) -> None:
    run = ResearchRun.create(tmp_path, "run-01", _manifest())
    opened = ResearchRun.open(tmp_path, "run-01")
    assert opened.manifest()["run_id"] == "run-01"
    assert run.path == tmp_path / "run-01"


def test_reused_run_ids_refuse(tmp_path: Path) -> None:
    ResearchRun.create(tmp_path, "run-01", _manifest())
    with pytest.raises(ConversationError, match="already used"):
        ResearchRun.create(tmp_path, "run-01", _manifest())


def test_partial_reservations_block_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between the directory and the manifest leaves a blocked run."""
    monkeypatch.setattr(
        runroot,
        "_exclusive_write",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("simulated crash")),
    )
    with pytest.raises(ConversationError, match="blocked"):
        ResearchRun.create(tmp_path, "run-01", _manifest())
    monkeypatch.undo()
    # The directory exists without a complete reservation: never a replay.
    with pytest.raises(ConversationError, match="blocked"):
        ResearchRun.open(tmp_path, "run-01")


def test_symlink_escapes_refuse(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real)
    with pytest.raises(ConversationError, match="symlink"):
        ResearchRun.create(linked, "run-01", _manifest())


def test_stage_chain_reservation_and_completion(tmp_path: Path) -> None:
    run = ResearchRun.create(tmp_path, "run-01", _manifest())
    with pytest.raises(ConversationError, match="was not reserved"):
        run.complete_stage("freeze", {})
    # Calibration before a completed freeze refuses.
    with pytest.raises(ConversationError):
        run.reserve_stage("calibration")
    run.reserve_stage("freeze")
    # Concurrent or duplicate reservation of the same stage refuses.
    with pytest.raises(ConversationError, match="already reserved"):
        run.reserve_stage("freeze")
    run.complete_stage("freeze", {"case_count": 9})
    with pytest.raises(ConversationError, match="already complete"):
        run.complete_stage("freeze", {"case_count": 9})
    assert run.require_stage("freeze") == {"case_count": 9}
    assert run.stage_status("freeze") == "complete"
    run.reserve_stage("calibration")
    assert run.stage_status("calibration") == "reserved"


def test_manifest_tampering_refuses(tmp_path: Path) -> None:
    run = ResearchRun.create(tmp_path, "run-01", _manifest())
    run.reserve_stage("freeze")
    run.complete_stage("freeze", {"case_count": 9})
    manifest = run.path / "manifest.json"
    original = manifest.read_bytes()
    manifest.write_bytes(original[:-3])
    with pytest.raises(ConversationError, match="tampered"):
        run.manifest()
    with pytest.raises(ConversationError):
        run.require_stage("freeze")


def test_stage_records_bind_to_the_manifest(tmp_path: Path) -> None:
    """A manifest rewritten consistently with its state still cannot adopt
    stage records that ran under the earlier manifest."""
    import hashlib
    import json

    run = ResearchRun.create(tmp_path, "run-01", _manifest())
    run.reserve_stage("freeze")
    run.complete_stage("freeze", {"case_count": 9})
    manifest_path = run.path / "manifest.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    document["seed"] = 1
    payload = json.dumps(document, sort_keys=True, indent=2) + "\n"
    manifest_path.write_text(payload, encoding="utf-8")
    state_path = run.path / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["manifest_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    state_path.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ConversationError, match="different manifest"):
        run.require_stage("freeze")
    # The rewritten manifest itself still loads.
    assert run.manifest()["seed"] == 1


def test_turn_records_are_durable_and_validated(tmp_path: Path) -> None:
    run = ResearchRun.create(tmp_path, "run-01", _manifest())
    run.record_turn({"turn_id": "t-1", "status": "answered"})
    run.record_turn({"turn_id": "t-2", "status": "error", "reason": "synthetic_fault"})
    turns = run.read_turns()
    assert [turn["turn_id"] for turn in turns] == ["t-1", "t-2"]
    with pytest.raises(ConversationError):
        run.record_turn({"status": "no-id"})


def test_summaries_refuse_private_material(tmp_path: Path) -> None:
    run = ResearchRun.create(tmp_path, "run-01", _manifest())
    run.write_summary("counts", {"approvals": 3, "nested": {"unavailable": 1}})
    assert run.read_summary("counts")["approvals"] == 3
    for private in (
        {"claim": "text"},
        {"nested": {"draft": "text"}},
        {"items": [{"question": "text"}]},
    ):
        with pytest.raises(ConversationError, match="private"):
            run.write_summary("bad", private)
    with pytest.raises(ConversationError, match="slug"):
        run.write_summary("Bad Name", {"approvals": 0})
    with pytest.raises(ConversationError, match="already exists"):
        run.write_summary("counts", {"approvals": 0})


def test_manifest_validation(tmp_path: Path) -> None:
    for missing in ("run_id", "labels_sha256", "seed", "synthetic", "environment"):
        manifest = _manifest()
        del manifest[missing]  # type: ignore[arg-type]
        with pytest.raises(ConversationError):
            ResearchRun.create(tmp_path, "run-02", manifest)  # type: ignore[arg-type]
    manifest = _manifest()
    manifest["verifier_temperature"] = 0
    with pytest.raises(ConversationError):
        ResearchRun.create(tmp_path, "run-03", manifest)
    manifest = _manifest()
    manifest["seed"] = True
    with pytest.raises(ConversationError):
        ResearchRun.create(tmp_path, "run-04", manifest)
