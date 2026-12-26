"""Backup verification: inventory, mirror, restore and receipts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.conversation import ConversationError
from app.conversation.v2 import backup
from app.conversation.v2.runroot import ResearchRun


def _populate(root: Path) -> None:
    (root / "a").mkdir(parents=True)
    (root / "a" / "one.json").write_text('{"v": 1}\n', encoding="utf-8")
    (root / "a" / "two.json").write_text('{"v": 2}\n', encoding="utf-8")
    (root / "b").mkdir()
    (root / "b" / "three.json").write_text('{"v": 3}\n', encoding="utf-8")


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


def _run(tmp_path: Path) -> ResearchRun:
    return ResearchRun.create(tmp_path / "runs", "run-01", _manifest())


def test_hash_inventory_counts_and_digests(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _populate(source)
    inventory = backup.hash_inventory(source)
    assert inventory["file_count"] == 3
    assert inventory["total_bytes"] == sum(
        path.stat().st_size
        for path in (
            source / "a" / "one.json",
            source / "a" / "two.json",
            source / "b" / "three.json",
        )
    )
    assert [entry["path"] for entry in inventory["files"]] == [
        "a/one.json",
        "a/two.json",
        "b/three.json",
    ]


def test_mirror_never_overwrites(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _populate(source)
    destination = tmp_path / "backup"
    backup.mirror(source, destination)
    with pytest.raises(ConversationError, match="never overwrite"):
        backup.mirror(source, destination)


def test_restore_requires_empty_scratch(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _populate(source)
    destination = tmp_path / "backup"
    backup.mirror(source, destination)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "occupied").write_text("x", encoding="utf-8")
    with pytest.raises(ConversationError, match="empty scratch"):
        backup.restore(destination, scratch)


def test_restore_verifies_every_byte(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _populate(source)
    destination = tmp_path / "backup"
    backup.mirror(source, destination)
    inventory = backup.hash_inventory(source)
    scratch = tmp_path / "scratch"
    backup.restore(destination, scratch)
    backup.verify_against_inventory(scratch, inventory)
    # A flipped byte in the restored copy refuses.
    (scratch / "a" / "one.json").write_text('{"v": 9}\n', encoding="utf-8")
    with pytest.raises(ConversationError, match="differ"):
        backup.verify_against_inventory(scratch, inventory)
    # A missing file refuses.
    (scratch / "a" / "one.json").unlink()
    with pytest.raises(ConversationError, match="file set"):
        backup.verify_against_inventory(scratch, inventory)
    # An extra file refuses.
    scratch2 = tmp_path / "scratch2"
    backup.restore(destination, scratch2)
    (scratch2 / "extra").write_text("x", encoding="utf-8")
    with pytest.raises(ConversationError, match="file set"):
        backup.verify_against_inventory(scratch2, inventory)


def test_independent_destinations(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    run_root.mkdir()
    backup.validate_destination(tmp_path / "elsewhere", run_root)
    with pytest.raises(ConversationError, match="outside"):
        backup.validate_destination(run_root / "inside", run_root)
    with pytest.raises(ConversationError, match="must not contain"):
        backup.validate_destination(run_root.parent, run_root)
    with pytest.raises(ConversationError, match="absolute"):
        backup.validate_destination(Path("relative"), run_root)
    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ConversationError, match="symlink"):
        backup.validate_destination(linked, run_root)


def test_backup_and_verify_roundtrip(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _populate(source)
    destination = tmp_path / "backup"
    scratch = tmp_path / "scratch"
    report = backup.backup_and_verify(source, destination / "copy", scratch / "copy")
    assert report["verified"] is True
    assert report["file_count"] == 3
    assert report["restored_sha256"] == report["inventory_sha256"]


def test_receipts_block_progression(tmp_path: Path) -> None:
    run = _run(tmp_path)
    source = tmp_path / "source"
    _populate(source)
    # Copy the run itself as the backed-up payload.
    destination = tmp_path / "backups"
    scratch = tmp_path / "scratch"
    report = backup.backup_and_verify(run.path, destination / "run-01", scratch / "run-01")
    backup.write_receipt(run, "freeze", report)
    receipt = backup.require_receipt(run, "freeze")
    assert receipt["verified"] is True
    # A missing receipt blocks.
    with pytest.raises(ConversationError, match="lacks a backup receipt"):
        backup.require_receipt(run, "calibration")
    # A tampered mirror blocks.
    mirrored = destination / "run-01" / "manifest.json"
    original = mirrored.read_bytes()
    mirrored.write_bytes(original[:-2])
    with pytest.raises(ConversationError, match="mirror changed"):
        backup.require_receipt(run, "freeze")
    # A deleted file inside the mirror blocks.
    mirrored.write_bytes(original)
    (destination / "run-01" / "manifest.json").unlink()
    with pytest.raises(ConversationError, match="mirror changed"):
        backup.require_receipt(run, "freeze")
    # A deleted mirror blocks.
    mirrored.write_bytes(original)
    import shutil

    shutil.rmtree(destination / "run-01")
    with pytest.raises(ConversationError, match="missing"):
        backup.require_receipt(run, "freeze")
    # Duplicate receipts refuse.
    (destination / "run-01").mkdir(parents=True)
    (destination / "run-01" / "manifest.json").write_bytes(original)
    report2 = dict(report)
    with pytest.raises(ConversationError, match="already exists"):
        backup.write_receipt(run, "freeze", report2)


def test_symlinked_files_refuse_inventory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "real.json").write_text("{}", encoding="utf-8")
    (source / "linked.json").symlink_to(source / "real.json")
    with pytest.raises(ConversationError, match="symlink"):
        backup.hash_inventory(source)


def test_receipt_documents_are_json(tmp_path: Path) -> None:
    run = _run(tmp_path)
    source = tmp_path / "source"
    _populate(source)
    destination = tmp_path / "backups"
    scratch = tmp_path / "scratch"
    report = backup.backup_and_verify(run.path, destination / "run-01", scratch / "run-01")
    backup.write_receipt(run, "freeze", report)
    raw = json.loads((run.receipts_path / "freeze.json").read_text(encoding="utf-8"))
    assert raw["stage"] == "freeze"
    assert raw["verified"] is True
