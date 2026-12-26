"""The explicit private run root for v2 evaluation research.

Every run lives outside all worktrees under an owner-configured root
(for example ``~/Vigilante-research-artifacts/<run-id>/``). There is no
default write to a shared run: every write goes through an explicitly
opened run with its own immutable manifest.

Rules from the Stage A specification:

- Run IDs are validated and single-use. A reused, partially reserved or
  tampered run refuses; a crash leaves a consumed or blocked run, never
  an automatic replay.
- Freeze and every scoring stage reserve atomically (exclusive create)
  before any work; duplicate and concurrent attempts fail closed.
- The manifest is immutable: each stage records the manifest digest it
  ran under, and progression verifies it never changed.
- Per-turn records are durable (fsync) and include failures.
- Private raw data and redacted summaries live in separate directories,
  and summaries refuse private material.
- Symlink escapes refuse: writes stay inside the real run directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.conversation import ConversationError
from app.conversation.v2 import STAGE_REQUIRES
from app.retrieval.corpus import canonical_json

RUN_ROOT_ENV = "VIGILANTE_RESEARCH_ROOT"
DEFAULT_RUN_ROOT = Path.home() / "Vigilante-research-artifacts"

_RUN_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")

INPUTS_DIR = "inputs"
MANIFEST_NAME = "manifest.json"
STATE_NAME = "state.json"
RAW_DIR = "raw"
SUMMARY_DIR = "summary"
STAGES_DIR = "stages"
RECEIPTS_DIR = "receipts"
TURNS_NAME = "turns.ndjson"

REQUIRED_MANIFEST_KEYS = (
    "run_id",
    "suite_version",
    "split",
    "inputs",
    "labels_sha256",
    "code_revision",
    "generator_revision",
    "verifier_revision",
    "verifier_temperature",
    "settings_sha256",
    "prompts_sha256",
    "seed",
    "environment",
    "dependencies_sha256",
    "synthetic",
)

# Summary documents never carry private material; raw text stays in raw/.
PRIVATE_SUMMARY_KEYS = frozenset(
    {
        "claim",
        "claims",
        "passage",
        "passages",
        "text",
        "draft",
        "question",
        "rationale",
        "source_text",
        "answer",
    }
)


def validate_run_id(run_id: str) -> None:
    """Run IDs are lowercase, digits and dashes only, so they can never
    traverse directories or hide a symlink component."""
    if not _RUN_ID.match(run_id):
        raise ConversationError(
            "run ids are 1-64 characters of lowercase letters, digits and dashes"
        )


def run_root_from_env() -> Path:
    """The configured private run root; never inside a worktree by convention."""
    root = os.environ.get(RUN_ROOT_ENV)
    return Path(root).expanduser() if root else DEFAULT_RUN_ROOT


def _exclusive_write(path: Path, payload: bytes, *, mode: int = 0o600) -> None:
    """Create one file exclusively; an existing path refuses."""
    handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
    try:
        os.write(handle, payload)
        os.fsync(handle)
    finally:
        os.close(handle)


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _ensure_real_dir(path: Path) -> Path:
    """A directory that exists, is not a symlink, and resolves inside itself."""
    if path.is_symlink():
        raise ConversationError(f"{path} is a symlink; refusing run-root writes")
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise ConversationError(f"{path} is not a directory")
    return path


class ResearchRun:
    """One reserved evaluation run under the private run root."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    @property
    def raw_path(self) -> Path:
        return self._path / RAW_DIR

    @property
    def summary_path(self) -> Path:
        return self._path / SUMMARY_DIR

    @property
    def receipts_path(self) -> Path:
        return self._path / RECEIPTS_DIR

    @classmethod
    def create(cls, root: Path, run_id: str, manifest: dict[str, Any]) -> ResearchRun:
        """Reserve one run atomically and write its immutable manifest.

        Refuses reused IDs, partial reservations (a run directory without a
        complete manifest) and any symlink between the root and the run.
        A failure after the directory is created leaves the run blocked;
        a new run ID is required. There is never an automatic replay.
        """
        validate_run_id(run_id)
        validate_manifest(manifest)
        _ensure_real_dir(root)
        if root.is_symlink() or not root.is_dir():
            raise ConversationError(f"the run root {root} is not a real directory")
        path = root / run_id
        if path.is_symlink():
            raise ConversationError(f"{path} is a symlink; refusing run-root writes")
        try:
            path.mkdir()
        except FileExistsError:
            raise ConversationError(
                f"run id {run_id!r} is already used; runs never replay"
            ) from None
        if path.resolve().parent != root.resolve():
            raise ConversationError("the run path escaped the root; refusing")
        try:
            payload = (canonical_json(manifest) + "\n").encode("utf-8")
            _exclusive_write(path / MANIFEST_NAME, payload)
            state = {
                "status": "reserved",
                "manifest_sha256": _digest(payload),
                "created": _now(),
            }
            _exclusive_write(path / STATE_NAME, (canonical_json(state) + "\n").encode("utf-8"))
        except OSError:
            # The directory exists without a complete reservation: the run is
            # blocked forever, which is the specified crash behaviour.
            raise ConversationError(
                f"run {run_id!r} is blocked by an incomplete reservation; use a new run id"
            ) from None
        return cls(path)

    @classmethod
    def open(cls, root: Path, run_id: str) -> ResearchRun:
        """Open an existing run; a missing, partial or tampered run refuses."""
        validate_run_id(run_id)
        path = root / run_id
        if not path.is_dir() or path.is_symlink():
            raise ConversationError(f"run {run_id!r} does not exist under {root}")
        manifest_path = path / MANIFEST_NAME
        state_path = path / STATE_NAME
        if not manifest_path.is_file() or not state_path.is_file():
            raise ConversationError(f"run {run_id!r} is blocked by an incomplete reservation")
        return cls(path)

    def manifest_digest(self) -> str:
        payload = self._read_bytes(self._path / MANIFEST_NAME)
        return _digest(payload)

    def manifest(self) -> dict[str, Any]:
        """The immutable manifest; tampering refuses before any parsing."""
        digest = self.manifest_digest()
        state = _load_json_bytes(self._read_bytes(self._path / STATE_NAME))
        if state.get("manifest_sha256") != digest:
            raise ConversationError("the run manifest was tampered with after the freeze")
        document = _load_json_bytes(self._read_bytes(self._path / MANIFEST_NAME))
        return document

    def _read_bytes(self, path: Path) -> bytes:
        if path.is_symlink() or not path.is_file():
            raise ConversationError(f"{path} is missing or is a symlink")
        return path.read_bytes()

    def _stage_dir(self) -> Path:
        directory = self._path / STAGES_DIR
        _ensure_real_dir(directory)
        return directory

    def reserve_stage(self, stage: str) -> None:
        """Atomically reserve one stage before any work happens.

        Refuses a stage that is already reserved (duplicate or concurrent
        attempt) and a stage whose chain is incomplete.
        """
        if stage not in STAGE_REQUIRES:
            raise ConversationError(f"unknown v2 stage {stage!r}")
        manifest_digest = self.manifest_digest()
        for required in STAGE_REQUIRES[stage]:
            self.require_stage(required)
        lock = self._stage_dir() / f"{stage}.lock"
        if lock.is_symlink():
            raise ConversationError(f"the {stage} reservation is a symlink; refusing")
        if lock.exists():
            raise ConversationError(
                f"stage {stage!r} is already reserved for this run; runs never replay"
            )
        record = {
            "stage": stage,
            "manifest_sha256": manifest_digest,
            "reserved": _now(),
        }
        try:
            _exclusive_write(lock, (canonical_json(record) + "\n").encode("utf-8"))
        except FileExistsError:
            raise ConversationError(
                f"stage {stage!r} is already reserved for this run; runs never replay"
            ) from None

    def complete_stage(self, stage: str, record: dict[str, Any]) -> None:
        """Complete one reserved stage with its durable output record."""
        if stage not in STAGE_REQUIRES:
            raise ConversationError(f"unknown v2 stage {stage!r}")
        lock = self._stage_dir() / f"{stage}.lock"
        if not lock.is_file():
            raise ConversationError(f"stage {stage!r} was not reserved before completion")
        target = self._stage_dir() / f"{stage}.json"
        if target.exists():
            raise ConversationError(f"stage {stage!r} is already complete")
        document = {
            "stage": stage,
            "manifest_sha256": self.manifest_digest(),
            "completed": _now(),
            "record": record,
        }
        try:
            _exclusive_write(target, (canonical_json(document) + "\n").encode("utf-8"))
        except FileExistsError:
            raise ConversationError(f"stage {stage!r} is already complete") from None

    def require_stage(self, stage: str) -> dict[str, Any]:
        """Return a completed stage record, verifying the manifest digest."""
        target = self._stage_dir() / f"{stage}.json"
        raw = self._read_bytes(target)
        document = _load_json_bytes(raw)
        if document.get("stage") != stage:
            raise ConversationError(f"the {stage} stage record is malformed")
        if document.get("manifest_sha256") != self.manifest_digest():
            raise ConversationError(f"the {stage} stage ran under a different manifest")
        record = document.get("record")
        if not isinstance(record, dict):
            raise ConversationError(f"the {stage} stage record is malformed")
        return record

    def stage_status(self, stage: str) -> str:
        """'complete', 'reserved' or 'absent' for reporting."""
        directory = self._stage_dir()
        if (directory / f"{stage}.json").is_file():
            return "complete"
        if (directory / f"{stage}.lock").is_file():
            return "reserved"
        return "absent"

    def record_turn(self, record: dict[str, Any]) -> None:
        """Append one durable per-turn record, failures included."""
        if not isinstance(record, dict) or "turn_id" not in record:
            raise ConversationError("per-turn records need a turn id")
        _ensure_real_dir(self.raw_path)
        turns = self.raw_path / TURNS_NAME
        if turns.is_symlink():
            raise ConversationError("the turn record file is a symlink; refusing")
        line = canonical_json(record) + "\n"
        handle = os.open(turns, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        try:
            os.write(handle, line.encode("utf-8"))
            os.fsync(handle)
        finally:
            os.close(handle)

    def read_turns(self) -> list[dict[str, Any]]:
        turns = self.raw_path / TURNS_NAME
        if not turns.is_file():
            return []
        records = []
        for line in turns.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            document = _load_json_bytes(line.encode("utf-8"))
            records.append(document)
        return records

    def write_snapshot(self, name: str, files: dict[str, bytes]) -> dict[str, str]:
        """Privately snapshot canonical input files inside the run.

        Corrections r01, finding 2: the run carries restorable copies of
        the data its stages actually consume, written exclusively so a
        snapshot never changes after the freeze.
        """
        if not re.match(r"^[a-z0-9][a-z0-9-]{0,63}$", name):
            raise ConversationError("snapshot names are lowercase slugs")
        directory = self._path / INPUTS_DIR / name
        _ensure_real_dir(directory)
        digests: dict[str, str] = {}
        for file_name, payload in sorted(files.items()):
            if "/" in file_name or not file_name.endswith(".json"):
                raise ConversationError("snapshot file names are flat JSON names")
            target = directory / file_name
            try:
                _exclusive_write(target, payload)
            except FileExistsError:
                raise ConversationError(
                    f"snapshot {name}/{file_name} already exists; runs never replay"
                ) from None
            digests[file_name] = _digest(payload)
        return digests

    def verify_snapshot(self, name: str, digests: dict[str, str]) -> None:
        """Fail closed when snapshotted inputs changed or went missing."""
        directory = self._path / INPUTS_DIR / name
        for file_name, expected in sorted(digests.items()):
            target = directory / file_name
            if target.is_symlink() or not target.is_file():
                raise ConversationError(f"snapshot {name}/{file_name} is missing")
            if _digest(target.read_bytes()) != expected:
                raise ConversationError(f"snapshot {name}/{file_name} changed after the freeze")

    def snapshot_bytes(self, name: str, file_name: str) -> bytes:
        target = self._path / INPUTS_DIR / name / file_name
        return self._read_bytes(target)

    def write_summary(self, name: str, document: dict[str, Any]) -> Path:
        """Write one redacted summary; private material refuses.

        Raw claim, passage, question and draft text stays in the private
        raw directory; summaries carry only counts, decisions and IDs.
        """
        if not re.match(r"^[a-z0-9][a-z0-9-]{0,63}$", name):
            raise ConversationError("summary names are lowercase slugs")
        _check_no_private_material(document)
        _ensure_real_dir(self.summary_path)
        target = self.summary_path / f"{name}.json"
        try:
            _exclusive_write(target, (canonical_json(document) + "\n").encode("utf-8"))
        except FileExistsError:
            raise ConversationError(f"summary {name!r} already exists") from None
        return target

    def read_summary(self, name: str) -> dict[str, Any]:
        target = self.summary_path / f"{name}.json"
        return _load_json_bytes(self._read_bytes(target))


def _load_json_bytes(raw: bytes) -> dict[str, Any]:
    """Parse a JSON object; malformed or non-object content refuses."""
    try:
        document = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ConversationError("a run file is malformed JSON") from None
    if not isinstance(document, dict):
        raise ConversationError("a run file is not a JSON object")
    return document


def _check_no_private_material(document: dict[str, Any], *, prefix: str = "") -> None:
    for key, value in document.items():
        if isinstance(key, str) and key in PRIVATE_SUMMARY_KEYS:
            raise ConversationError(f"summaries never carry private material (key {prefix or key})")
        if isinstance(value, dict):
            _check_no_private_material(value, prefix=f"{prefix}{key}.")
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _check_no_private_material(item, prefix=f"{prefix}{key}[].")


def validate_manifest(manifest: dict[str, Any]) -> None:
    """The immutable manifest records every identity the run depends on."""
    missing = [key for key in REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ConversationError(f"the run manifest lacks required keys: {sorted(missing)}")
    if not isinstance(manifest["run_id"], str) or not isinstance(manifest["suite_version"], str):
        raise ConversationError("the run manifest identities are malformed")
    if not isinstance(manifest["inputs"], list):
        raise ConversationError("the run manifest inputs are malformed")
    for item in manifest["inputs"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ConversationError("the run manifest inputs are malformed")
        if not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64:
            raise ConversationError("the run manifest inputs are malformed")
    for key in (
        "labels_sha256",
        "code_revision",
        "generator_revision",
        "verifier_revision",
        "settings_sha256",
        "prompts_sha256",
        "dependencies_sha256",
    ):
        if not isinstance(manifest[key], str) or not manifest[key]:
            raise ConversationError(f"the run manifest {key} is malformed")
    temperature = manifest["verifier_temperature"]
    if not isinstance(temperature, float) or temperature <= 0:
        raise ConversationError("the run manifest verifier temperature is malformed")
    if not isinstance(manifest["seed"], int) or isinstance(manifest["seed"], bool):
        raise ConversationError("the run manifest seed is malformed")
    if not isinstance(manifest["environment"], dict):
        raise ConversationError("the run manifest environment is malformed")
    if not isinstance(manifest["synthetic"], bool):
        raise ConversationError("the run manifest must state whether it is synthetic")
    if manifest["run_id"] and not _RUN_ID.match(manifest["run_id"]):
        raise ConversationError("the run manifest run id is malformed")


__all__ = [
    "DEFAULT_RUN_ROOT",
    "MANIFEST_NAME",
    "PRIVATE_SUMMARY_KEYS",
    "RAW_DIR",
    "RECEIPTS_DIR",
    "REQUIRED_MANIFEST_KEYS",
    "ResearchRun",
    "RUN_ROOT_ENV",
    "STAGES_DIR",
    "SUMMARY_DIR",
    "TURNS_NAME",
    "run_root_from_env",
    "validate_manifest",
    "validate_run_id",
]
