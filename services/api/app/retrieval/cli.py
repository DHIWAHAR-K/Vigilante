"""Command-line interface for Vigilante Phase 02 retrieval.

Usage (run from services/api):

    python -m app.retrieval.cli build --corpus DIR --index PATH
    python -m app.retrieval.cli search --index PATH --manifest PATH --query TEXT [--k N]
    python -m app.retrieval.cli ask --index PATH --manifest PATH --question TEXT [--k N]
    python -m app.retrieval.cli show --index PATH --manifest PATH --passage-id ID
    python -m app.retrieval.cli evaluate --corpus DIR --questions PATH \
        --judgments PATH --report PATH [--index-out PATH]
    python -m app.retrieval.cli demo --corpus DIR

Exit codes: 0 success (including an abstained answer, which is a valid
outcome), 1 data or integrity failure with an actionable message, 2 usage
error. Every command prints one JSON document on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from app.retrieval.answer import ask, show
from app.retrieval.corpus import load_corpus, manifest_digest, read_manifest
from app.retrieval.errors import RetrievalError, UsageError
from app.retrieval.evaluation import evaluate, load_judgments, load_questions
from app.retrieval.ranking import RetrievalIndex, build_index, load_index, search

EXIT_OK = 0
EXIT_DATA = 1
EXIT_USAGE = 2


def _emit(document: Any) -> None:
    print(json.dumps(document, ensure_ascii=False, indent=2))


def _manifest_digest(manifest_path: Path) -> str:
    return manifest_digest(read_manifest(manifest_path))


def _open_index(args: argparse.Namespace) -> RetrievalIndex:
    index = load_index(Path(args.index))
    digest = _manifest_digest(Path(args.manifest))
    index.verify_manifest(digest)
    return index


def _cmd_build(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest) if args.manifest else Path(args.corpus) / "manifest.json"
    sources, digest = load_corpus(manifest_path)
    index = build_index(sources, digest)
    index.write(Path(args.index))
    _emit(
        {
            "built": True,
            "index_path": str(Path(args.index)),
            "index_sha256": hashlib.sha256(index.to_json().encode("utf-8")).hexdigest(),
            "manifest_digest": digest,
            "source_count": len(sources),
            "passage_count": index.n_passages,
        }
    )
    return EXIT_OK


def _cmd_search(args: argparse.Namespace) -> int:
    index = _open_index(args)
    hits = search(index, args.query, args.k)
    _emit(
        {
            "query": args.query,
            "k": args.k,
            "results": [
                {
                    "passage_id": hit.passage_id,
                    "score": hit.score,
                    "excerpt": hit.text,
                    "source_url": hit.source_url,
                    "start": hit.start,
                    "end": hit.end,
                }
                for hit in hits
            ],
        }
    )
    return EXIT_OK


def _cmd_ask(args: argparse.Namespace) -> int:
    index = _open_index(args)
    _emit(ask(index, args.question, args.k))
    return EXIT_OK


def _cmd_show(args: argparse.Namespace) -> int:
    index = _open_index(args)
    _emit(show(index, args.passage_id))
    return EXIT_OK


def _cmd_evaluate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest) if args.manifest else Path(args.corpus) / "manifest.json"
    started = time.perf_counter()
    sources, digest = load_corpus(manifest_path)
    index = build_index(sources, digest)
    build_time_ms = (time.perf_counter() - started) * 1000.0
    if args.index_out:
        index.write(Path(args.index_out))
    index_bytes = len(index.to_json().encode("utf-8"))
    index_sha256 = hashlib.sha256(index.to_json().encode("utf-8")).hexdigest()
    questions = load_questions(Path(args.questions))
    judgments = load_judgments(Path(args.judgments))
    data_provenance: dict[str, Any] | None = None
    if args.data_provenance:
        try:
            data_provenance = json.loads(args.data_provenance)
        except json.JSONDecodeError as error:
            print(f"usage error: --data-provenance must be JSON: {error}", file=sys.stderr)
            return EXIT_USAGE
    report = evaluate(
        index=index,
        questions=questions,
        judgments=judgments,
        corpus_kind=args.corpus_kind,
        build_time_ms=build_time_ms,
        index_bytes=index_bytes,
        index_sha256=index_sha256,
        splits=tuple(s.strip() for s in args.splits.split(",") if s.strip()),
        data_provenance=data_provenance,
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _emit(
        {
            "report_path": str(report_path),
            "status": report["status"],
            "splits_scored": report["splits_scored"],
            "inputs": report["inputs"],
            "corpus": report["corpus"],
            "metrics": report["metrics"],
            "timing": {
                "p50_ms": report["timing"]["p50_ms"],
                "p95_ms": report["timing"]["p95_ms"],
            },
            "failures": report["failures"],
            "data_provenance": report["data_provenance"],
            "local_generator_comparison": report["local_generator_comparison"],
        }
    )
    if report["failures"]:
        print(
            f"evaluation incomplete: {len(report['failures'])} query-local failure(s); "
            "the report was written with per-query failure records",
            file=sys.stderr,
        )
        return EXIT_DATA
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    """Offline synthetic demo: a known question and a zero-overlap question."""
    known_question = "When did Starlight Hill Observatory open?"
    # Verified to share zero word-run tokens with the demo corpus vocabulary.
    unrelated_question = "Who narrated Glacier Chronicles?"
    manifest_path = Path(args.manifest) if args.manifest else Path(args.corpus) / "manifest.json"
    sources, digest = load_corpus(manifest_path)
    index = build_index(sources, digest)
    known = ask(index, known_question)
    unrelated = ask(index, unrelated_question)
    known_ok = (
        known["status"] == "answered"
        and known["citations"][0]["source_url"].startswith("https://observatory.example.invalid/")
        and "1998" in (known["answer"] or "")
    )
    unrelated_ok = unrelated["status"] == "abstained"
    _emit(
        {
            "demo": "retrieval-demo",
            "known_question": known,
            "unrelated_question": unrelated,
            "known_question_opens_exact_source": known_ok,
            "unrelated_question_abstains": unrelated_ok,
        }
    )
    if not (known_ok and unrelated_ok):
        print(
            "demo failed expectations: the known question must open the exact source "
            "and the zero-overlap question must abstain",
            file=sys.stderr,
        )
        return EXIT_DATA
    return EXIT_OK


def _parse_int(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"k must be an integer; got {value!r}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.retrieval.cli",
        description="Vigilante Phase 02 reproducible retrieval",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="build an index from a corpus manifest")
    build.add_argument("--corpus", required=True, help="corpus directory")
    build.add_argument("--manifest", help="manifest path (default: <corpus>/manifest.json)")
    build.add_argument("--index", required=True, help="output index path")
    build.set_defaults(func=_cmd_build)

    search_parser = subparsers.add_parser("search", help="rank passages for a query")
    search_parser.add_argument("--index", required=True, help="index path")
    search_parser.add_argument("--manifest", required=True, help="corpus manifest path")
    search_parser.add_argument("--query", required=True, help="query text")
    search_parser.add_argument("--k", type=_parse_int, default=10, help="result count 1..100")
    search_parser.set_defaults(func=_cmd_search)

    ask_parser = subparsers.add_parser("ask", help="answer a question extractively")
    ask_parser.add_argument("--index", required=True, help="index path")
    ask_parser.add_argument("--manifest", required=True, help="corpus manifest path")
    ask_parser.add_argument("--question", required=True, help="question text")
    ask_parser.add_argument("--k", type=_parse_int, default=10, help="result count 1..100")
    ask_parser.set_defaults(func=_cmd_ask)

    show_parser = subparsers.add_parser("show", help="reopen a passage span and verify it")
    show_parser.add_argument("--index", required=True, help="index path")
    show_parser.add_argument("--manifest", required=True, help="corpus manifest path")
    show_parser.add_argument("--passage-id", required=True, help="canonical passage ID")
    show_parser.set_defaults(func=_cmd_show)

    evaluate_parser = subparsers.add_parser("evaluate", help="run the frozen evaluation")
    evaluate_parser.add_argument("--corpus", required=True, help="corpus directory")
    evaluate_parser.add_argument(
        "--manifest", help="manifest path (default: <corpus>/manifest.json)"
    )
    evaluate_parser.add_argument("--questions", required=True, help="frozen questions JSON")
    evaluate_parser.add_argument("--judgments", required=True, help="frozen judgments JSON")
    evaluate_parser.add_argument("--report", required=True, help="output report path")
    evaluate_parser.add_argument("--index-out", help="optional path to write the built index")
    evaluate_parser.add_argument(
        "--corpus-kind", default="synthetic", help="corpus kind label for the report"
    )
    evaluate_parser.add_argument(
        "--splits",
        default="development,held_out",
        help="comma-separated splits to score (development, held_out)",
    )
    evaluate_parser.add_argument(
        "--data-provenance",
        default=None,
        help="JSON object recorded in the report as data provenance",
    )
    evaluate_parser.set_defaults(func=_cmd_evaluate)

    demo = subparsers.add_parser("demo", help="offline synthetic retrieval demo")
    demo.add_argument("--corpus", required=True, help="corpus directory")
    demo.add_argument("--manifest", help="manifest path (default: <corpus>/manifest.json)")
    demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        status: int = args.func(args)
        return status
    except UsageError as error:
        print(f"usage error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (RetrievalError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_DATA


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
