"""Verification research commands. Held-out scoring is explicit and single-use."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.neural_ranking import RankingError
from app.verification import VerificationError, experiment
from app.verification.smoke import run_smoke


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.verification.cli")
    parser.add_argument(
        "command",
        choices=(
            "smoke",
            "prepare",
            "train",
            "calibrate",
            "reload",
            "freeze",
            "eval",
            "probe-scores",
        ),
    )
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "smoke":
            result: object = run_smoke()
        elif args.command == "prepare":
            result = experiment.prepare()
        elif args.command == "train":
            result = experiment.train(args.device)
        elif args.command == "calibrate":
            result = experiment.calibrate(args.device)
        elif args.command == "reload":
            result = experiment.reload_check(args.device)
        elif args.command == "freeze":
            result = experiment.freeze()
        elif args.command == "probe-scores":
            result = experiment.probe_scores(experiment.CHECKPOINT, args.device)
        else:
            result = experiment.evaluate_models(args.device, args.held_out, args.manifest)
    except (VerificationError, RankingError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
