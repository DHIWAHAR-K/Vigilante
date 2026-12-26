"""Conversation research commands. The test run is explicit and single-use."""

from __future__ import annotations

import argparse
import json
import sys

from app.conversation import ConversationError
from app.conversation.experiment import calibrate as calibrate_command
from app.conversation.experiment import eval_test as eval_test_command
from app.conversation.experiment import freeze as freeze_command
from app.conversation.longcontext import load_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.conversation.cli")
    parser.add_argument(
        "command",
        choices=(
            "check-suites",
            "calibrate",
            "freeze",
            "eval-test",
            "eval-e2e",
            "review-packet",
        ),
    )
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    parser.add_argument(
        "--real",
        action="store_true",
        help="eval-e2e: real local generation and Phase 05 verification (needs env)",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "check-suites":
            report: object = {
                split: {
                    "pairs": len(cases),
                    "families": len({case.family for case in cases}),
                    "labels": {
                        label: sum(case.label == label for case in cases)
                        for label in ("supported", "contradicted", "insufficient")
                    },
                    "mandatory": sum(case.mandatory for case in cases),
                }
                for split, cases in (
                    (split, load_cases(split)) for split in ("calibration", "test")
                )
            }
        elif args.command == "calibrate":
            report = calibrate_command(args.device)
        elif args.command == "freeze":
            report = freeze_command()
        elif args.command == "eval-e2e":
            if args.real:
                from app.conversation.evaluation import real_e2e

                report = real_e2e(args.device)
            else:
                from app.conversation.evaluation import development_e2e

                report = development_e2e()
        elif args.command == "review-packet":
            from app.conversation.review import write_review_packet

            report = write_review_packet()
        else:
            report = eval_test_command(args.device)
    except (ConversationError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
