"""Neural ranking commands (run from services/api).

    python -m app.neural_ranking.cli smoke
    python -m app.neural_ranking.cli index   --corpus DIR --corpus-kind wikipedia
    python -m app.neural_ranking.cli prepare --triples PATH
    python -m app.neural_ranking.cli train   [--device mps] [--microbatch N]
    python -m app.neural_ranking.cli reload
    python -m app.neural_ranking.cli freeze  --corpus DIR --corpus-kind wikipedia
    python -m app.neural_ranking.cli eval    --corpus DIR --corpus-kind wikipedia
    python -m app.neural_ranking.cli eval    ... --held-out --manifest PATH

Exit codes: 0 success, 1 blocked, integrity or incomplete run, 2 usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from app.neural_ranking import RankingError
from app.neural_ranking.artifacts import ARTIFACTS_PATH, approved_entry, model_dir
from app.neural_ranking.backends import Encoder, FakeEncoder, FakeScorer, PairScorer
from app.neural_ranking.dense import DenseIndex, build_dense, load_dense
from app.neural_ranking.evaluation import Runtime, evaluate_split, measure_latency
from app.neural_ranking.pilot import normalize, read_triples, write_pilot
from app.neural_ranking.report import markdown_summary
from app.neural_ranking.run_manifest import claim_held_out, code_hashes, require_frozen
from app.neural_ranking.settings import (
    digest,
    file_sha256,
    load_settings,
    read_json,
    write_json,
)
from app.neural_ranking.torch_backend import (
    TorchEncoder,
    TorchScorer,
    directory_revision,
    environment,
    resolve_device,
)
from app.neural_ranking.training import reload_check, train
from app.retrieval.corpus import load_corpus
from app.retrieval.errors import RetrievalError, UsageError
from app.retrieval.evaluation import load_judgments, load_questions, validate_evaluation_inputs
from app.retrieval.ranking import RetrievalIndex, build_index

REPO = Path(__file__).resolve().parents[4]
FIXTURES = REPO / "tests" / "fixtures" / "retrieval"
WIKIPEDIA = REPO / "benchmarks" / "wikipedia"
OUTPUT = REPO / ".retrieval" / "ranking"
LOCAL = REPO / "data" / "ranking"


def _benchmark(args: argparse.Namespace) -> Path:
    return WIKIPEDIA if args.corpus_kind == "wikipedia" else FIXTURES


def _open(
    args: argparse.Namespace,
) -> tuple[RetrievalIndex, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Load the corpus and frozen benchmark, verifying committed pins."""
    settings = load_settings()
    corpus = Path(args.corpus)
    sources, manifest = load_corpus(corpus / "manifest.json")
    index = build_index(sources, manifest)
    questions = load_questions(_benchmark(args) / "questions.json")
    judgments = load_judgments(_benchmark(args) / "judgments.json")
    validate_evaluation_inputs(index, questions, judgments)
    frozen = {
        "index_sha256": hashlib.sha256(index.to_json().encode("utf-8")).hexdigest(),
        "manifest_digest": manifest,
        "source_count": len(index.sources),
        "passage_count": index.n_passages,
        "questions_sha256": digest(questions),
        "judgment_sha256": judgments["judgment_sha256"],
        "families_sha256": digest(judgments["source_families"]),
    }
    if args.corpus_kind == "wikipedia":
        drift = sorted(k for k, v in settings["wikipedia_pins"].items() if frozen.get(k) != v)
        if drift:
            raise RankingError(f"benchmark drift from committed pins: {', '.join(drift)}")
    frozen["passage_ids_sha256"] = digest(index.passage_ids_sorted)
    return index, questions, judgments, {"settings": settings, "hashes": frozen}


def _encoder(args: argparse.Namespace, settings: dict[str, Any]) -> Encoder:
    if args.backend == "fake":
        return FakeEncoder()
    directory = model_dir("dense_encoder")
    config = settings["encoder"]
    return TorchEncoder(
        directory,
        approved_entry("dense_encoder")["revision"],
        resolve_device(args.device),
        config["max_length"],
        config["batch_size"],
    )


def _cache(args: argparse.Namespace) -> Path:
    return Path(args.out) / f"dense-{args.corpus_kind}-{args.backend}"


def _train_dir(args: argparse.Namespace) -> Path:
    return Path(args.train_dir)


def cmd_index(args: argparse.Namespace) -> dict[str, Any]:
    index, _, _, context = _open(args)
    started = time.perf_counter()
    encoder = _encoder(args, context["settings"])
    load_seconds = time.perf_counter() - started
    dense = build_dense(index, encoder, _cache(args))
    return {
        "cold_load_seconds": load_seconds,
        "build_seconds": dense.header["build_seconds"],
        "passages": len(dense.ids),
        "truncated_passages": dense.header["truncated_passages"],
        "vectors_sha256": dense.header["vectors_sha256"],
        "frozen": context["hashes"],
    }


def cmd_prepare(args: argparse.Namespace) -> dict[str, Any]:
    entry = approved_entry("training_triples")
    source = Path(args.triples)
    expected = entry.get("range_bytes") or entry["size"]
    if source.stat().st_size != expected:
        raise RankingError(f"training source must be exactly {expected} bytes")
    receipt = read_json(source.parent / "receipt.json")
    if receipt.get("sha256") != file_sha256(source):
        raise RankingError("training source differs from its fetch receipt")
    sources, _ = load_corpus(Path(args.corpus) / "manifest.json")
    index = build_index(sources, "exclusion-only")
    questions = load_questions(WIKIPEDIA / "questions.json")
    questions += load_questions(FIXTURES / "questions.json")
    return write_pilot(
        source,
        Path(args.pilot),
        load_settings(),
        {normalize(q["text"]) for q in questions},
        {normalize(p["text"]) for p in index.passages.values()},
        {
            "url": entry["url"],
            "revision": entry["revision"],
            "license": entry["license"],
            "range_bytes": entry.get("range_bytes"),
            "limitations": "exact-match exclusion only; pretrained model exposure is unknown",
        },
        allow_truncated=entry.get("range_bytes") is not None,
    )


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    approved_entry("training_triples")
    pilot = Path(args.pilot)
    return train(
        model_dir("cross_encoder"),
        _train_dir(args),
        read_triples(pilot, "train"),
        read_triples(pilot, "validation"),
        load_settings(),
        args.device,
        args.microbatch,
        {
            "pilot": read_json(pilot / "pilot.json"),
            "stock_revision": approved_entry("cross_encoder")["revision"],
        },
    )


def cmd_reload(args: argparse.Namespace) -> dict[str, Any]:
    return reload_check(_train_dir(args), load_settings())


def _frozen_state(args: argparse.Namespace, context: dict[str, Any]) -> dict[str, Any]:
    cache = read_json(_cache(args).with_suffix(".json"))
    state = {
        "backend": args.backend,
        "settings_sha256": digest(context["settings"]),
        "artifacts_sha256": file_sha256(ARTIFACTS_PATH),
        "code": code_hashes(),
        "benchmark": context["hashes"],
        "vectors_sha256": cache["vectors_sha256"],
    }
    if args.backend == "torch":
        state["device"] = resolve_device(args.device)
        state["stock_revision"] = directory_revision(model_dir("cross_encoder"))
        state["tuned_revision"] = directory_revision(_train_dir(args) / "trained")
    return state


def cmd_freeze(args: argparse.Namespace) -> dict[str, Any]:
    _, _, _, context = _open(args)
    state = _frozen_state(args, context)
    manifest = {**state, "manifest_sha256": digest(state)}
    path = Path(args.manifest)
    write_json(path, manifest)
    return {"manifest": str(path), "manifest_sha256": manifest["manifest_sha256"]}


def cmd_eval(args: argparse.Namespace) -> dict[str, Any]:
    index, questions, judgments, context = _open(args)
    settings = context["settings"]
    graded = validate_evaluation_inputs(index, questions, judgments)
    split = "held_out" if args.held_out else "development"
    if args.held_out:
        if not args.manifest:
            raise UsageError("--held-out requires a frozen --manifest")
        manifest = read_json(Path(args.manifest))
        require_frozen(manifest, _frozen_state(args, context))
    started = time.perf_counter()
    encoder = _encoder(args, settings)
    scorers: dict[str, PairScorer] = {}
    directories: dict[str, Path] = {}
    if args.backend == "fake":
        scorers = {"stock": FakeScorer(), "tuned": FakeScorer()}
    else:
        config = settings["reranker"]
        device = resolve_device(args.device)
        directories["stock"] = model_dir("cross_encoder")
        if (_train_dir(args) / "trained").is_dir():
            directories["tuned"] = _train_dir(args) / "trained"
        elif args.held_out:
            raise RankingError("held-out comparison requires the trained checkpoint")
        for name, directory in directories.items():
            scorers[name] = TorchScorer(
                directory, device, config["max_length"], config["batch_size"]
            )
    load_seconds = time.perf_counter() - started
    checkpoint_bytes = {
        name: sum(p.stat().st_size for p in directory.iterdir() if p.is_file())
        for name, directory in directories.items()
    }
    dense: DenseIndex = load_dense(index, encoder, _cache(args))
    runtime = Runtime(index, dense, encoder, scorers, settings)
    if args.held_out:
        claim_held_out(Path(args.marker), manifest["manifest_sha256"])
    result = evaluate_split(runtime, questions, graded, split)
    complete = not result["failures"] and set(scorers) == {"stock", "tuned"}
    report = {
        "status": "complete" if complete else "incomplete",
        "backend": args.backend,
        "corpus_kind": args.corpus_kind,
        "device": resolve_device(args.device) if args.backend == "torch" else "cpu",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "inputs": context["hashes"],
        "settings": settings,
        "cold_load_seconds": load_seconds,
        "dense_build_seconds": dense.header["build_seconds"],
        "truncated_passages": dense.header["truncated_passages"],
        "checkpoint_bytes": checkpoint_bytes,
        "environment": environment(resolve_device(args.device)) if args.backend == "torch" else {},
        "splits": {split: result},
        "latency_ms": None if args.held_out else measure_latency(runtime, questions),
        "truncated_rerank_pairs": {
            name: getattr(s, "truncated_pairs", 0) for name, s in scorers.items()
        },
        "process_max_rss": {
            "value": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "unit": "bytes on macOS, KiB on Linux; process RSS, not device memory",
        },
    }
    name = f"{args.corpus_kind}-{args.backend}-{split}"
    write_json(Path(args.out) / f"report-{name}.json", report)
    (Path(args.out) / f"summary-{name}.md").write_text(markdown_summary(report), "utf-8")
    return {
        "status": report["status"],
        "report": str(Path(args.out) / f"report-{name}.json"),
        "candidate_digest": result["candidates"]["digest"],
        "summary": {k: v for k, v in result["summary"].items() if k != "paired"},
    }


def cmd_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """CPU-only fake end-to-end run on the synthetic fixtures."""
    with tempfile.TemporaryDirectory() as directory:
        options = ["--corpus", str(FIXTURES / "corpus"), "--corpus-kind", "synthetic"]
        options += ["--backend", "fake", "--out", directory]
        parser = build_parser()
        indexed = cmd_index(parser.parse_args(["index", *options]))
        manifest = str(Path(directory) / "run-manifest.json")
        development = cmd_eval(parser.parse_args(["eval", *options]))
        cmd_freeze(parser.parse_args(["freeze", *options, "--manifest", manifest]))
        marker = str(Path(directory) / "held-out.used")
        held_out = cmd_eval(
            parser.parse_args(
                ["eval", *options, "--held-out", "--manifest", manifest, "--marker", marker]
            )
        )
    statuses = {development["status"], held_out["status"]}
    return {
        "status": "complete" if statuses == {"complete"} else "incomplete",
        "backend": "fake (contract smoke, not research evidence)",
        "passages": indexed["passages"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neural-ranking")
    commands = parser.add_subparsers(dest="command", required=True)
    handlers = {
        "smoke": cmd_smoke,
        "index": cmd_index,
        "prepare": cmd_prepare,
        "train": cmd_train,
        "reload": cmd_reload,
        "freeze": cmd_freeze,
        "eval": cmd_eval,
    }
    for name, handler in handlers.items():
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--corpus", default=str(REPO / "data" / "retrieval-wikipedia"))
        sub.add_argument("--corpus-kind", choices=("wikipedia", "synthetic"), default="wikipedia")
        sub.add_argument("--backend", choices=("torch", "fake"), default="torch")
        sub.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
        sub.add_argument("--out", default=str(OUTPUT))
        sub.add_argument("--pilot", default=str(LOCAL / "pilot"))
        sub.add_argument("--train-dir", default=str(LOCAL / "checkpoints" / "run-1"))
        sub.add_argument(
            "--triples", default=str(LOCAL / "training" / "triples.train.small.tar.gz")
        )
        sub.add_argument("--microbatch", type=int)
        sub.add_argument("--manifest")
        sub.add_argument("--marker", default=str(OUTPUT / "held-out.used"))
        sub.add_argument("--held-out", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "freeze" and not args.manifest:
        args.manifest = str(Path(args.out) / "run-manifest.json")
    try:
        result = args.handler(args)
    except UsageError as error:
        print(f"usage error: {error}", file=sys.stderr)
        return 2
    except (RetrievalError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result.get("status") == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
