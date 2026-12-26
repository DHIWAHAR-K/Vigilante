"""Backup verification for the v2 evaluation pipeline.

Real use requires an owner-approved independent destination (passed
explicitly or through ``VIGILANTE_V2_BACKUP_DEST``); nothing here ever
uploads automatically — there is no network code at all.

The verification loop is offline and byte-exact:

1. Hash inventory of the run directory (every file, relative path,
   sha256, byte count, plus a self digest).
2. Mirror the run to the destination without overwriting anything.
3. Restore the mirror into empty scratch storage.
4. Compare every restored byte by digest and verify the file count.
5. Write a receipt into the run; scoring and every later stage require
   a valid receipt and block on any failure.

Demonstrating this on disposable synthetic directories, as the tests
and the rehearsal do, is not proof of an independent backup: that
needs an owner-approved destination on separate storage.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from app.conversation import ConversationError
from app.conversation.v2.runroot import ResearchRun, _exclusive_write, _now
from app.neural_ranking.settings import file_sha256
from app.retrieval.corpus import canonical_json

BACKUP_DEST_ENV = "VIGILANTE_V2_BACKUP_DEST"


def _safe_files(root: Path) -> list[Path]:
    """Every real file under root; symlink components refuse."""
    if root.is_symlink():
        raise ConversationError(f"{root} is a symlink; refusing backup work")
    files: list[Path] = []
    for current, directories, names in os.walk(root, followlinks=False):
        here = Path(current)
        for name in directories:
            if (here / name).is_symlink():
                raise ConversationError(f"{here / name} is a symlink; refusing backup work")
        for name in names:
            candidate = here / name
            if candidate.is_symlink():
                raise ConversationError(f"{candidate} is a symlink; refusing backup work")
            if candidate.is_file():
                files.append(candidate)
    return sorted(files, key=lambda path: str(path.relative_to(root)))


def hash_inventory(root: Path) -> dict[str, Any]:
    """A complete digest inventory of one directory tree."""
    if not root.is_dir():
        raise ConversationError(f"{root} is not a directory to inventory")
    entries = []
    total_bytes = 0
    for path in _safe_files(root):
        size = path.stat().st_size
        total_bytes += size
        entries.append(
            {
                "path": str(path.relative_to(root)),
                "sha256": file_sha256(path),
                "bytes": size,
            }
        )
    payload = {
        "files": entries,
        "file_count": len(entries),
        "total_bytes": total_bytes,
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return {**payload, "inventory_sha256": digest}


def validate_destination(destination: Path, run_root: Path) -> None:
    """The backup destination must be independent of the run root."""
    if not destination.is_absolute():
        raise ConversationError("the backup destination must be an absolute path")
    destination_resolved = destination.resolve()
    run_resolved = run_root.resolve()
    if destination_resolved == run_resolved or run_resolved in destination_resolved.parents:
        raise ConversationError("the backup destination must be outside the run root")
    if destination_resolved in run_resolved.parents:
        raise ConversationError("the backup destination must not contain the run root")
    if destination.is_symlink():
        raise ConversationError("the backup destination is a symlink; refusing")


def mirror(source: Path, destination: Path) -> dict[str, Any]:
    """Copy every file without overwriting; any existing target refuses."""
    for path in _safe_files(source):
        target = destination / path.relative_to(source)
        if target.exists():
            raise ConversationError(f"{target} already exists; mirrors never overwrite")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = path.read_bytes()
        handle = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            os.write(handle, payload)
            os.fsync(handle)
        finally:
            os.close(handle)
        if hashlib.sha256(payload).hexdigest() != file_sha256(path):
            raise ConversationError(f"the mirror of {path.name} changed in flight")
    return hash_inventory(destination)


def restore(backup: Path, scratch: Path) -> dict[str, Any]:
    """Restore a mirror into empty scratch storage and compare bytes."""
    if scratch.exists():
        if any(scratch.iterdir()):
            raise ConversationError("restore requires empty scratch storage")
    return mirror(backup, scratch)


def verify_against_inventory(restored: Path, inventory: dict[str, Any]) -> dict[str, Any]:
    """Every file must match its recorded digest, and counts must agree."""
    current = hash_inventory(restored)
    recorded = {entry["path"]: entry for entry in inventory["files"]}
    actual = {entry["path"]: entry for entry in current["files"]}
    if set(recorded) != set(actual):
        raise ConversationError("the restored file set differs from the inventory")
    for name, entry in recorded.items():
        if actual[name]["sha256"] != entry["sha256"]:
            raise ConversationError(f"the restored bytes of {name} differ from the inventory")
    if current["file_count"] != inventory["file_count"]:
        raise ConversationError("the restored file count differs from the inventory")
    return current


def backup_and_verify(run_root: Path, destination: Path, scratch: Path) -> dict[str, Any]:
    """Inventory, mirror, restore and compare; returns the receipt record."""
    validate_destination(destination, run_root)
    if scratch.exists() and any(scratch.iterdir()):
        raise ConversationError("restore requires empty scratch storage")
    validate_destination(scratch, run_root)
    inventory = hash_inventory(run_root)
    mirror_inventory = mirror(run_root, destination)
    if mirror_inventory["file_count"] != inventory["file_count"]:
        raise ConversationError("the mirror file count differs from the inventory")
    restore(destination, scratch)
    restored = verify_against_inventory(scratch, inventory)
    return {
        "inventory_sha256": inventory["inventory_sha256"],
        "file_count": inventory["file_count"],
        "total_bytes": inventory["total_bytes"],
        "mirror_sha256": mirror_inventory["inventory_sha256"],
        "restored_sha256": restored["inventory_sha256"],
        "verified": True,
        "destination": str(destination),
    }


def write_receipt(run: ResearchRun, stage: str, report: dict[str, Any]) -> Path:
    """Persist one backup receipt inside the run (exclusive create)."""
    from app.conversation.v2.runroot import RECEIPTS_DIR

    directory = run.path / RECEIPTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink():
        raise ConversationError("the receipts directory is a symlink; refusing")
    target = directory / f"{stage}.json"
    document = {
        "stage": stage,
        "run_id": run.path.name,
        "manifest_sha256": run.manifest_digest(),
        "written": _now(),
        **report,
    }
    try:
        _exclusive_write(target, (canonical_json(document) + "\n").encode("utf-8"))
    except FileExistsError:
        raise ConversationError(f"a {stage} receipt already exists") from None
    return target


def require_receipt(run: ResearchRun, stage: str) -> dict[str, Any]:
    """A valid receipt for the stage, re-verified against the mirror.

    Blocks progression when the receipt is missing, unverified, or when
    the backup mirror no longer matches the inventory it recorded (a
    deleted or tampered backup).
    """
    import json

    from app.conversation.v2.runroot import RECEIPTS_DIR

    target = run.path / RECEIPTS_DIR / f"{stage}.json"
    if target.is_symlink() or not target.is_file():
        raise ConversationError(f"stage {stage!r} lacks a backup receipt; progression blocked")
    document = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("stage") != stage:
        raise ConversationError(f"the {stage} backup receipt is malformed")
    # Corrections r01, finding 2: receipts are bound to one run, its
    # manifest and its stage; a swapped receipt refuses.
    if document.get("run_id") != run.path.name:
        raise ConversationError(
            f"the {stage} backup receipt belongs to another run; progression blocked"
        )
    if document.get("manifest_sha256") != run.manifest_digest():
        raise ConversationError(
            f"the {stage} backup receipt was written under a different manifest"
        )
    if not document.get("verified"):
        raise ConversationError(f"the {stage} backup receipt is not verified")
    destination = Path(str(document.get("destination")))
    if not destination.is_dir():
        raise ConversationError(f"the {stage} backup mirror is missing; progression blocked")
    mirror = hash_inventory(destination)
    if mirror["inventory_sha256"] != document.get("mirror_sha256"):
        raise ConversationError(f"the {stage} backup mirror changed; progression blocked")
    if mirror["file_count"] != document.get("file_count"):
        raise ConversationError(f"the {stage} backup mirror changed; progression blocked")
    return document


__all__ = [
    "BACKUP_DEST_ENV",
    "backup_and_verify",
    "hash_inventory",
    "mirror",
    "require_receipt",
    "restore",
    "validate_destination",
    "verify_against_inventory",
    "write_receipt",
]
