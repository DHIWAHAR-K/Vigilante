"""Real and smoke experiment stages; every output stays under ignored paths."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.neural_ranking.torch_backend import (
    directory_revision,
    environment,
    resolve_device,
    synchronize,
)
from app.verification import LABELS, POLICY_VERSION, VerificationError
from app.verification.adoption import (
    CALIBRATION_NAME,
    LOCK_NAME,
    MANIFEST_NAME,
    OUTCOME_KEYS,
    choose,
    mandatory_ids,
    require,
    valid_temperature,
    valid_threshold,
)
from app.verification.artifacts import approved_entry, artifact_dir
from app.verification.calibration import (
    GateCriteria,
    fit_temperature,
    gate_counts,
    select_threshold,
)
from app.verification.evaluation import (
    adoption_decision,
    build_manifest,
    claim_held_out,
    verify_manifest,
    write_adoption,
)
from app.verification.metrics import evaluate, macro_f1, predictions_for
from app.verification.models import LexicalControl, NliModel
from app.verification.pairs import Pair, normalize
from app.verification.policy import Scored, predicted, softmax
from app.verification.prepare import (
    PARTITIONS,
    build_splits,
    page_key,
    read_pairs,
    read_partition,
    write_pairs,
)
from app.verification.settings import (
    BENCHMARK_DIR,
    DATA_ROOT,
    FIXTURE_DIR,
    REPO_ROOT,
    SETTINGS_PATH,
    file_sha256,
    load_settings,
    read_json,
    write_json,
)

PREPARED = DATA_ROOT / "prepared"
REPORTS = DATA_ROOT / "reports"
CHECKPOINT = DATA_ROOT / "checkpoints" / "finetuned"
CALIBRATION = DATA_ROOT / CALIBRATION_NAME
MANIFEST = DATA_ROOT / MANIFEST_NAME
HELD_OUT_LOCK = DATA_ROOT / LOCK_NAME
ADOPTION = DATA_ROOT / "adoption.json"
CHALLENGE = BENCHMARK_DIR / "challenge.json"
PROBES = FIXTURE_DIR / "probes.json"
SPLITS = ("train", "selection", "calibration", "test")


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = read_json(path)["cases"]
    return cases


def case_pairs(cases: Sequence[dict[str, Any]]) -> list[Pair]:
    return [Pair(c["id"], c["passage"], c["claim"], c["label"], c["family"]) for c in cases]


def _criteria(settings: dict[str, Any]) -> GateCriteria:
    return GateCriteria(**settings["gate"])


def _excluded() -> tuple[set[str], set[str]]:
    """Benchmark articles, benchmark questions and authored fixtures."""
    wikipedia = REPO_ROOT / "benchmarks" / "wikipedia"
    manifest = read_json(wikipedia / "manifest.json")
    pages = {page_key(source["title"]) for source in manifest["sources"]}
    texts: set[str] = set()
    for path in (
        wikipedia / "questions.json",
        REPO_ROOT / "tests" / "fixtures" / "retrieval" / "questions.json",
    ):
        texts.update(normalize(q["text"]) for q in read_json(path)["questions"])
    for path in (CHALLENGE, PROBES):
        for case in load_cases(path):
            texts.update((normalize(case["claim"]), normalize(case["passage"])))
    return pages, texts


def _refuse_after_held_out() -> None:
    """A completed test run is never changed by rerunning an earlier stage."""
    if HELD_OUT_LOCK.exists():
        raise VerificationError("held-out evaluation already ran; its inputs stay frozen")


def _model_directories() -> dict[str, Path]:
    return {"stock": artifact_dir("nli_stock"), "finetuned": CHECKPOINT}


def current_inputs() -> dict[str, Any]:
    """Identities that calibration, freeze and the held-out run must share."""
    return {
        "policy_version": POLICY_VERSION,
        "settings_sha256": file_sha256(SETTINGS_PATH),
        "max_length": load_settings()["training"]["max_length"],
        "splits": {name: file_sha256(PREPARED / f"{name}.jsonl") for name in SPLITS},
        "models": {name: directory_revision(path) for name, path in _model_directories().items()},
    }


def record_training(record: dict[str, Any]) -> None:
    """Bind the training report to the saved checkpoint and its inputs."""
    record.update(
        trained_revision=directory_revision(CHECKPOINT),
        stock_model_version=directory_revision(artifact_dir("nli_stock")),
        train_file_sha256=file_sha256(PREPARED / "train.jsonl"),
        settings_sha256=file_sha256(SETTINGS_PATH),
    )
    write_json(REPORTS / "training.json", record)


def _require_current_training(inputs: dict[str, Any]) -> None:
    record = read_json(REPORTS / "training.json")
    require(
        record.get("trained_revision") == inputs["models"]["finetuned"]
        and record.get("stock_model_version") == inputs["models"]["stock"]
        and record.get("train_file_sha256") == inputs["splits"]["train"]
        and record.get("settings_sha256") == inputs["settings_sha256"],
        "the training record does not match the current checkpoint, split or settings",
    )


def prepare() -> dict[str, Any]:
    _refuse_after_held_out()
    settings = load_settings()
    directory = artifact_dir("vitaminc")
    rows = [
        row
        for partition in PARTITIONS
        for row in read_partition(directory / f"{partition}.jsonl", partition)
    ]
    pages, texts = _excluded()
    splits, report = build_splits(
        rows,
        settings["data"]["targets"],
        settings["seed"],
        settings["data"]["rows_per_group_cap"],
        pages,
        texts,
    )
    for name, pairs in splits.items():
        write_pairs(PREPARED / f"{name}.jsonl", pairs)
        report["splits"][name]["file_sha256"] = file_sha256(PREPARED / f"{name}.jsonl")
    report["source_revision"] = approved_entry("vitaminc")["revision"]
    report["prior_stock_exposure"] = (
        "unknown: the stock checkpoint lists SNLI and MultiNLI; its pretraining text may "
        "include Wikipedia pages also present in VitaminC"
    )
    write_json(REPORTS / "preparation.json", report)
    return report


def _model(directory: Path, device: str) -> Any:
    from app.verification.torch_model import TorchNliModel

    training = load_settings()["training"]
    return TorchNliModel(directory, device, training["max_length"], training["batch_size"])


def probe_report(model: NliModel) -> dict[str, Any]:
    """Accuracy with the correct direction and with premise/hypothesis swapped."""
    pairs = case_pairs(load_cases(PROBES))
    swapped = [Pair(p.pair_id, p.claim, p.passage, p.label, p.group) for p in pairs]
    result: dict[str, Any] = {"pairs": len(pairs)}
    for name, batch in (("passage_as_premise", pairs), ("swapped", swapped)):
        predictions = predictions_for(model.score(batch))
        result[name] = {
            "correct": sum(p == b.label for p, b in zip(predictions, batch, strict=True)),
            "predictions": dict(zip([b.pair_id for b in batch], predictions, strict=True)),
        }
    return result


def train(device: str) -> dict[str, Any]:
    from app.verification.training import fine_tune, overfit_smoke

    _refuse_after_held_out()
    (REPORTS / "reload.json").unlink(missing_ok=True)
    settings = load_settings()
    training = settings["training"]
    device = resolve_device(device)
    stock_dir = artifact_dir("nli_stock")
    sanity = probe_report(_model(stock_dir, device))
    if sanity["passage_as_premise"]["correct"] * 2 <= sanity["pairs"]:
        write_json(REPORTS / "sanity.json", sanity)
        raise VerificationError("stock direction/label sanity probes failed; stop")
    write_json(REPORTS / "sanity.json", sanity)
    pairs = read_pairs(PREPARED / "train.jsonl")
    smoke = overfit_smoke(_model(stock_dir, device), pairs, training["learning_rate"])
    model = _model(stock_dir, device)
    record = fine_tune(
        model,
        pairs,
        CHECKPOINT,
        learning_rate=training["learning_rate"],
        batch_size=training["batch_size"],
        epochs=training["epochs"],
        seed=settings["seed"],
    )
    # The in-memory trained model is the reference for the fresh-process reload.
    write_json(
        REPORTS / "probe-scores-trained.json",
        {"checkpoint_revision": directory_revision(CHECKPOINT), "probes": _probe_rows(model)},
    )
    record["overfit_smoke"] = smoke
    record["stock_revision"] = approved_entry("nli_stock")["revision"]
    record["environment"] = environment(device)
    record_training(record)
    return record


def _latency(model: Any, pairs: Sequence[Pair]) -> dict[str, Any]:
    model.score(pairs[:1])
    times = []
    for pair in pairs:
        start = time.perf_counter()
        model.score([pair])
        synchronize(model.device)
        times.append(time.perf_counter() - start)
    times.sort()
    return {
        "pairs": len(times),
        "p50_ms": 1000 * times[len(times) // 2],
        "p95_ms": 1000 * times[int(0.95 * (len(times) - 1))],
    }


def _scores(model: NliModel, pairs: Sequence[Pair]) -> tuple[list[Scored], list[str]]:
    return model.score(pairs), [str(pair.label) for pair in pairs]


def _finite_rows(scored: Sequence[Scored], gold: Sequence[str]) -> list[tuple[Any, str]]:
    return [(s.logits, g) for s, g in zip(scored, gold, strict=True) if s.logits is not None]


def calibrate(device: str) -> dict[str, Any]:
    _refuse_after_held_out()
    inputs = current_inputs()
    _require_current_training(inputs)
    settings = load_settings()
    criteria = _criteria(settings)
    device = resolve_device(device)
    selection = read_pairs(PREPARED / "selection.jsonl")
    calibration = read_pairs(PREPARED / "calibration.jsonl")
    directories = _model_directories()
    record: dict[str, Any] = {
        "policy_version": POLICY_VERSION,
        "device": device,
        "inputs": inputs,
        "models": {},
    }
    for name in ("lexical", "stock", "finetuned"):
        start = time.perf_counter()
        model: Any = LexicalControl() if name == "lexical" else _model(directories[name], device)
        cold_load = time.perf_counter() - start
        scored, gold = _scores(model, selection)
        entry: dict[str, Any] = {
            "model_version": model.version,
            "selection_macro_f1": macro_f1(gold, predictions_for(scored)),
        }
        scored, gold = _scores(model, calibration)
        temperature = fit_temperature(_finite_rows(scored, gold))
        rows = list(zip(scored, gold, strict=True))
        threshold = select_threshold(rows, temperature, criteria)
        entry.update(
            temperature=temperature,
            threshold=threshold,
            calibration_gate_counts=gate_counts(rows, temperature, threshold),
        )
        if name != "lexical":
            entry["latency"] = _latency(model, selection[:100])
            entry["cold_load_seconds"] = cold_load
            entry["environment"] = environment(device)
        record["models"][name] = entry
    record["chosen"] = choose(record["models"])
    require(current_inputs() == inputs, "inputs changed during calibration")
    record["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record["peak_memory_method"] = "getrusage ru_maxrss (bytes on macOS) for the whole process"
    write_json(CALIBRATION, record)
    # Detects edits to the fitted parameters between calibration and freeze.
    write_json(REPORTS / "calibration-receipt.json", {"sha256": file_sha256(CALIBRATION)})
    return record


def probe_scores(directory: Path, device: str) -> dict[str, Any]:
    model = _model(directory, device)
    return {"checkpoint_revision": model.version, "probes": _probe_rows(model)}


def _probe_rows(model: NliModel) -> list[dict[str, Any]]:
    pairs = case_pairs(load_cases(PROBES))
    results = []
    for pair, scored in zip(pairs, model.score(pairs), strict=True):
        if scored.logits is None:
            raise VerificationError(f"probe {pair.pair_id} produced no output")
        probabilities = softmax(scored.logits)
        results.append(
            {"id": pair.pair_id, "label": predicted(probabilities), "scores": list(probabilities)}
        )
    return results


def reload_check(device: str) -> dict[str, Any]:
    """Compare a fresh process loading the checkpoint with the trained model."""
    _refuse_after_held_out()
    # A crashed or failed attempt must not leave an earlier pass behind.
    (REPORTS / "reload.json").unlink(missing_ok=True)
    tolerance = load_settings()["training"]["reload_tolerance"]
    device = resolve_device(device)
    revision = directory_revision(CHECKPOINT)
    command = [sys.executable, "-m", "app.verification.cli", "probe-scores", "--device", device]
    output = subprocess.run(
        command, check=True, capture_output=True, text=True, cwd=REPO_ROOT / "services" / "api"
    ).stdout
    trained = read_json(REPORTS / "probe-scores-trained.json")
    fresh = json.loads(output)
    require(
        trained.get("checkpoint_revision") == fresh.get("checkpoint_revision") == revision,
        "reload evidence belongs to a different checkpoint",
    )
    first, second = trained["probes"], fresh["probes"]
    ids = [case["id"] for case in load_cases(PROBES)]
    require(
        [x["id"] for x in first] == ids == [y["id"] for y in second],
        "reload evidence covers different probes",
    )
    largest = max(
        abs(a - b)
        for x, y in zip(first, second, strict=True)
        for a, b in zip(x["scores"], y["scores"], strict=True)
    )
    same = [x["label"] for x in first] == [y["label"] for y in second]
    record = {
        "checkpoint_revision": revision,
        "probes_sha256": file_sha256(PROBES),
        "probe_ids": ids,
        "probes": len(first),
        "identical_labels": same,
        "largest_score_difference": largest,
        "tolerance": tolerance,
        "passed": same and largest <= tolerance and len(first) >= 16,
    }
    write_json(REPORTS / "reload.json", record)
    if not record["passed"]:
        raise VerificationError("fresh-process reload check failed")
    return record


def preflight() -> dict[str, Any]:
    """Everything that must agree before freezing or spending the held-out run."""
    for path in (CALIBRATION, REPORTS / "calibration-receipt.json", REPORTS / "reload.json"):
        require(path.is_file(), f"preflight requires {path.name}")
    calibration = read_json(CALIBRATION)
    require(
        read_json(REPORTS / "calibration-receipt.json").get("sha256") == file_sha256(CALIBRATION),
        "the calibration record was altered after calibration",
    )
    inputs = current_inputs()
    require(
        calibration.get("inputs") == inputs,
        "models, settings or prepared splits changed since calibration",
    )
    require(calibration.get("policy_version") == POLICY_VERSION, "stale policy version")
    models = calibration["models"]
    require(
        all(models[n]["model_version"] == revision for n, revision in inputs["models"].items()),
        "calibrated model versions differ from the models on disk",
    )
    require(calibration.get("chosen") == choose(models), "the chosen checkpoint is inconsistent")
    require(
        all(
            valid_temperature(m["temperature"])
            and (m["threshold"] is None or valid_threshold(m["threshold"]))
            for m in models.values()
        ),
        "calibrated temperature or threshold is out of range",
    )
    _require_current_training(inputs)
    reload = read_json(REPORTS / "reload.json")
    require(
        reload.get("passed") is True
        and reload.get("checkpoint_revision") == inputs["models"]["finetuned"]
        and reload.get("probes_sha256") == file_sha256(PROBES)
        and reload.get("probe_ids") == [case["id"] for case in load_cases(PROBES)]
        and reload.get("tolerance") == load_settings()["training"]["reload_tolerance"],
        "no current successful reload for the trained checkpoint",
    )
    require(bool(mandatory_ids(CHALLENGE)), "mandatory wrong-date cases are missing")
    return calibration


def _frozen_inputs() -> tuple[dict[str, Path], dict[str, Any]]:
    calibration = preflight()
    inputs = calibration["inputs"]
    files = {f"data/{name}": PREPARED / f"{name}.jsonl" for name in SPLITS}
    files.update(
        {f"code/{path.name}": path for path in sorted(Path(__file__).resolve().parent.glob("*.py"))}
    )
    files.update(
        settings=SETTINGS_PATH,
        challenge=CHALLENGE,
        probes=PROBES,
        calibration=CALIBRATION,
        training=REPORTS / "training.json",
        reload=REPORTS / "reload.json",
    )
    for name, directory in _model_directories().items():
        files.update(
            {f"model/{name}/{p.name}": p for p in sorted(directory.iterdir()) if p.is_file()}
        )
    values = {
        "policy_version": POLICY_VERSION,
        "inputs": inputs,
        "chosen": calibration["chosen"],
        "chosen_model_version": inputs["models"][calibration["chosen"]],
        "max_length": inputs["max_length"],
        "gate": load_settings()["gate"],
        "mandatory_ids": mandatory_ids(CHALLENGE),
        "thresholds": {n: m["threshold"] for n, m in calibration["models"].items()},
        "temperatures": {n: m["temperature"] for n, m in calibration["models"].items()},
    }
    return files, values


def freeze() -> dict[str, Any]:
    _refuse_after_held_out()
    manifest = build_manifest(*_frozen_inputs())
    write_json(MANIFEST, manifest)
    return {"manifest": str(MANIFEST), "sha256": file_sha256(MANIFEST)}


def evaluate_models(device: str, held_out: bool, manifest: Path | None) -> dict[str, Any]:
    """Development metrics by default; the frozen test runs once."""
    if held_out and manifest is None:
        raise VerificationError("--held-out requires --manifest")
    calibration = read_json(CALIBRATION)
    device = resolve_device(device)
    if held_out and manifest is not None:
        require(manifest.is_file(), "the frozen manifest is missing")
        sets = {
            "official_test": read_pairs(PREPARED / "test.jsonl"),
            "challenge": case_pairs(load_cases(CHALLENGE)),
        }
    else:
        sets = {name: read_pairs(PREPARED / f"{name}.jsonl") for name in SPLITS[1:3]}
    directories = _model_directories()
    models: dict[str, Any] = {
        name: LexicalControl() if name == "lexical" else _model(directories[name], device)
        for name in calibration["models"]
    }
    if held_out and manifest is not None:
        verify_manifest(manifest, build_manifest(*_frozen_inputs()))
        require(
            all(models[n].version == m["model_version"] for n, m in calibration["models"].items()),
            "loaded models differ from the calibrated ones",
        )
        claim_held_out(HELD_OUT_LOCK, manifest)
    report: dict[str, Any] = {"held_out": held_out, "chosen": calibration["chosen"], "sets": {}}
    errors: list[dict[str, Any]] = []
    mandatory = set(mandatory_ids(CHALLENGE))
    for name, entry in calibration["models"].items():
        model = models[name]
        for set_name, pairs in sets.items():
            scored, gold = _scores(model, pairs)
            report["sets"].setdefault(set_name, {})[name] = evaluate(
                scored,
                gold,
                [pair.group for pair in pairs],
                entry["temperature"],
                entry["threshold"],
            )
            if name != calibration["chosen"]:
                continue
            predictions = predictions_for(scored, entry["temperature"])
            for pair, item, prediction in zip(pairs, scored, predictions, strict=True):
                if prediction != pair.label:
                    probabilities = (
                        None
                        if item.logits is None
                        else dict(
                            zip(LABELS, softmax(item.logits, entry["temperature"]), strict=True)
                        )
                    )
                    errors.append(
                        {
                            "set": set_name,
                            "id": pair.pair_id,
                            "gold": pair.label,
                            "predicted": prediction,
                            "probabilities": probabilities,
                        }
                    )
            if held_out and set_name == "challenge":
                challenge_rows = [
                    (pair.pair_id, item)
                    for pair, item in zip(pairs, scored, strict=True)
                    if pair.pair_id in mandatory
                ]
            if held_out and set_name == "official_test":
                test_rows = list(zip(scored, gold, strict=True))
    label = "held-out" if held_out else "development"
    write_json(REPORTS / f"errors-{label}.json", {"errors": errors})
    if not held_out or manifest is None:
        write_json(REPORTS / f"evaluation-{label}.json", report)
        return report
    chosen = calibration["models"][calibration["chosen"]]
    adoption = adoption_decision(
        test_rows,
        challenge_rows,
        chosen["temperature"],
        chosen["threshold"],
        _criteria(load_settings()),
    )
    adoption["mandatory_ids"] = sorted(mandatory)
    report["gate_outcome"] = {key: adoption[key] for key in OUTCOME_KEYS}
    report_path = REPORTS / "evaluation-held-out.json"
    write_json(report_path, report)
    adoption.update(
        chosen=calibration["chosen"],
        model_version=chosen["model_version"],
        temperature=chosen["temperature"],
        threshold=chosen["threshold"],
        policy_version=POLICY_VERSION,
        max_length=calibration["inputs"]["max_length"],
        checkpoint=str(directories[calibration["chosen"]]),
        manifest_sha256=file_sha256(manifest),
        report_sha256=file_sha256(report_path),
    )
    write_adoption(ADOPTION, adoption)
    report["adoption"] = adoption
    return report
