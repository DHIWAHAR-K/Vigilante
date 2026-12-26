"""v2 evaluation commands. Separate from every Phase 06 (v1) command.

- ``smoke``: the full offline synthetic rehearsal on disposable
  directories; safe in CI, no models, no real data.
- ``preflight``: offline readiness checks for a run root and an
  owner-approved backup destination.
- ``freeze``, ``calibrate``, ``evaluate``, ``export-traces``,
  ``import-labels``: real stages, each requiring the stage's
  authorization environment variable, approved inputs, completed
  earlier stages and a valid backup receipt. Real model inference is
  not authorized in Stage A; calibration and evaluation accept
  synthetic rehearsal runs only.

Usage:
  python -m app.conversation.v2.cli <command> [options]

Options:
  --root PATH          private run root (default: $VIGILANTE_RESEARCH_ROOT
                       or ~/Vigilante-research-artifacts)
  --backup-destination PATH   owner-approved independent backup
                       destination (default: $VIGILANTE_V2_BACKUP_DEST)
  --run-id ID          the single-use run id for real stages
  --calibration PATH   authored v2 calibration bundle (freeze)
  --test PATH          authored v2 test bundle (freeze)
  --signoff PATH       human sign-off file (freeze)
  --labels PATH        human label file (import-labels)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.conversation import ConversationError
from app.conversation.v2 import pipeline
from app.conversation.v2.backup import BACKUP_DEST_ENV
from app.conversation.v2.runroot import run_root_from_env


def _backup_destination(args: argparse.Namespace) -> Path:
    import os

    raw: str | None = args.backup_destination or os.environ.get(BACKUP_DEST_ENV)
    destination = raw
    if destination is None and args.command in (
        "freeze",
        "calibrate",
        "evaluate",
        "export-traces",
        "import-labels",
    ):
        raise ConversationError(
            "real stages need an owner-approved independent backup destination; "
            "pass --backup-destination or set VIGILANTE_V2_BACKUP_DEST"
        )
    return Path(str(destination)).expanduser()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.conversation.v2.cli")
    parser.add_argument(
        "command",
        choices=(
            "smoke",
            "preflight",
            "freeze",
            "calibrate",
            "evaluate",
            "export-traces",
            "import-labels",
        ),
    )
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--backup-destination", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--signoff", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--scratch", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root if args.root is not None else run_root_from_env()
    try:
        report: object
        if args.command == "smoke":
            report = pipeline.run_rehearsal()
        elif args.command == "preflight":
            report = pipeline.preflight(root, _backup_destination(args))
        elif args.command == "freeze":
            from app.conversation.v2.authoring import load_v2_cases
            from app.neural_ranking.settings import read_json

            if (
                args.run_id is None
                or args.calibration is None
                or args.test is None
                or args.signoff is None
            ):
                raise ConversationError(
                    "freeze needs --run-id, --calibration, --test and --signoff "
                    "(explicit stage selection and approved inputs)"
                )
            calibration = load_v2_cases(args.calibration.expanduser())
            test = load_v2_cases(args.test.expanduser())
            signoff = read_json(args.signoff.expanduser())
            run = pipeline.freeze(
                root,
                args.run_id,
                calibration,
                test,
                signoff,
                backup_destination=_backup_destination(args),
                scratch=_scratch(args),
            )
            report = {"run": str(run.path), "stage": "freeze"}
        else:
            if args.run_id is None:
                raise ConversationError(f"{args.command} needs --run-id (explicit stage selection)")
            destination = _backup_destination(args)
            scratch = _scratch(args)
            if args.command == "calibrate":
                report = pipeline.calibrate(
                    root, args.run_id, backup_destination=destination, scratch=scratch
                )
            elif args.command == "evaluate":
                report = pipeline.evaluate(
                    root, args.run_id, backup_destination=destination, scratch=scratch
                )
            elif args.command == "export-traces":
                report = pipeline.export_traces(
                    root, args.run_id, backup_destination=destination, scratch=scratch
                )
            else:
                from app.neural_ranking.settings import read_json

                if args.labels is None:
                    raise ConversationError("import-labels needs --labels")
                labels = read_json(args.labels.expanduser())
                report = pipeline.import_labels(
                    root, args.run_id, labels, backup_destination=destination, scratch=scratch
                )
    except (ConversationError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, default=str))
    return 0


def _scratch(args: argparse.Namespace) -> Path:
    """Scratch storage for restore rehearsals; a subdirectory of the
    system temp directory unless explicitly configured."""
    if args.scratch is not None:
        return Path(args.scratch)
    import tempfile

    return Path(tempfile.gettempdir()) / "vigilante-v2-restore"


if __name__ == "__main__":
    sys.exit(main())
