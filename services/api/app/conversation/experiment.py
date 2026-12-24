"""Long-context aggregation research: calibration, freeze and the one test run.

Every output stays under the ignored ``data/conversation/`` directory. The
Phase 05 verifier checkpoint is reused read-only through the owner-configured
adoption record; nothing here trains, retunes or publishes anything.

Flow (milestones 2 and 3):

1. ``calibrate`` scores the calibration split once for every strategy
   (full passage, best single sentence, bounded windows), searches thresholds
   on calibration only and records the feasible policy with the highest
   supported recall. The Phase 05 threshold is never inherited.
2. ``freeze`` writes the manifest of frozen hashes and a single-use lock.
3. ``eval-test`` scores the untouched test split exactly once with the frozen
   policy, compares against full passage on identical pairs, applies the gate
   (precision, false approvals, minimum approvals, mandatory controls,
   recall gain) and writes an adoption record only when every target passes.

A failed gate is reported honestly: automatic mode stays disabled and the
research outcome is documented. The window score cache is shared across
strategies so every comparison runs on identical model output over identical
pairs.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.conversation import CONVERSATION_POLICY_VERSION, ConversationError
from app.conversation.aggregation import (
    AggregationPolicy,
    PairDecision,
    SelectionPolicy,
    aggregate,
    gate_rows,
    meets_gate,
    passage_windows,
    select_candidates,
    supported_recall,
)
from app.conversation.longcontext import SETTINGS_PATH, Case, frozen_inputs, load_cases
from app.neural_ranking.settings import file_sha256, read_json, write_json
from app.neural_ranking.torch_backend import directory_revision, environment, resolve_device
from app.verification import SUPPORTED, VerificationError
from app.verification.adoption import validate_adoption
from app.verification.pairs import Pair
from app.verification.policy import Scored

DATA_ROOT = Path(__file__).resolve().parents[4] / "data" / "conversation"
REPORTS = DATA_ROOT / "reports"
CALIBRATION_REPORT = DATA_ROOT / "calibration-report.json"
MANIFEST = DATA_ROOT / "run-manifest.json"
LOCK = DATA_ROOT / "heldout.lock"
SCORED_LOCK = DATA_ROOT / "scored.lock"
TEST_REPORT = REPORTS / "evaluation-test.json"
ADOPTION = DATA_ROOT / "adoption.json"
VERIFIER_ADOPTION_ENV = "VIGILANTE_VERIFIER_ADOPTION"
BATCH_SIZE = 16

FULL_PASSAGE = "full_passage"
SINGLE_SENTENCE = "single_sentence"
BASELINES = (FULL_PASSAGE, SINGLE_SENTENCE)


def _is_baseline(strategy: str) -> bool:
    """Baselines are calibration-only comparators, never deployable policies."""
    return strategy in BASELINES


def _environment_record(device: str) -> dict[str, Any]:
    """Best-effort device and version record; optional dependencies may be absent."""
    try:
        return environment(resolve_device(device))
    except Exception:
        return {"method": "optional dependencies not installed; device not recorded"}


def _settings() -> dict[str, Any]:
    return read_json(SETTINGS_PATH)


def _verifier_policy() -> Any:
    path = os.environ.get(VERIFIER_ADOPTION_ENV)
    if not path:
        raise ConversationError(
            "set VIGILANTE_VERIFIER_ADOPTION to the Phase 05 adoption record; "
            "the checkpoint is reused read-only"
        )
    try:
        return validate_adoption(Path(path))
    except VerificationError as error:
        raise ConversationError(f"the Phase 05 adoption record is unusable: {error}") from None


def _model(policy: Any, device: str) -> Any:
    from app.verification.torch_model import TorchNliModel

    return TorchNliModel(policy.checkpoint, resolve_device(device), policy.max_length)


def _score_batches(model: Any, pairs: list[Pair]) -> list[Scored]:
    """Score in fixed batches off the hot path; output order is input order."""
    scored: list[Scored] = []
    for start in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[start : start + BATCH_SIZE]
        began = time.monotonic()
        output = model.score(batch)
        if len(output) != len(batch):
            raise ConversationError("the model returned the wrong number of scores")
        scored.extend(output)
        print(
            f"  scored {min(start + BATCH_SIZE, len(pairs))}/{len(pairs)} pairs "
            f"({time.monotonic() - began:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
    return scored


class SplitScores:
    """Every model output needed to evaluate any sub-policy on one split."""

    def __init__(self, cases: Sequence[Case]) -> None:
        self.cases = list(cases)
        self.full: list[Scored] = []
        # Per case: candidate windows in widest selection order, and scores.
        self.windows: list[list[Any]] = []
        self.window_scores: list[list[Scored]] = []

    def score(self, model: Any, settings: dict[str, Any]) -> None:
        widest = _widest_policy(settings)
        full_pairs = [Pair(case.case_id, case.passage, case.claim) for case in self.cases]
        self.full = _score_batches(model, full_pairs)
        window_pairs: list[Pair] = []
        for case in self.cases:
            windows = select_candidates(case.claim, passage_windows(case.passage, widest), widest)
            self.windows.append(windows)
            window_pairs.extend(Pair(case.case_id, window.text, case.claim) for window in windows)
        flat = _score_batches(model, window_pairs)
        cursor = 0
        for windows in self.windows:
            count = len(windows)
            self.window_scores.append(flat[cursor : cursor + count])
            cursor += count


def _widest_policy(settings: dict[str, Any]) -> SelectionPolicy:
    alignment = settings["alignment"]
    selection = settings["selection"]
    return SelectionPolicy(
        max_window_sentences=max(int(value) for value in selection["window_sentence_grid"]),
        max_window_code_points=int(alignment["max_window_code_points"]),
        max_candidates=max(int(value) for value in selection["candidate_grid"]),
    )


def _strategy_policy(strategy: str, settings: dict[str, Any]) -> SelectionPolicy | None:
    """Map a strategy name to its selection policy; None means full passage."""
    code_points = int(settings["alignment"]["max_window_code_points"])
    if strategy == FULL_PASSAGE:
        return None
    if strategy == SINGLE_SENTENCE:
        return SelectionPolicy(
            max_window_sentences=1, max_window_code_points=code_points, max_candidates=1
        )
    size, candidates = (int(part) for part in strategy.split(":"))
    return SelectionPolicy(
        max_window_sentences=size, max_window_code_points=code_points, max_candidates=candidates
    )


def _single_decision(scored: Scored, temperature: float, threshold: float | None) -> PairDecision:
    """One verifier decision read as a pair decision (no aggregation)."""
    from app.verification.policy import decide as verifier_decide

    outcome = verifier_decide(scored, temperature, threshold)
    if outcome.decision == "approved":
        return PairDecision("approved", outcome.reason, outcome.label, outcome.score, 0)
    if outcome.decision == "unavailable":
        return PairDecision("unavailable", outcome.reason)
    return PairDecision("withheld", outcome.reason)


def _decide(
    scores: SplitScores,
    strategy: str,
    temperature: float,
    threshold: float | None,
    settings: dict[str, Any],
) -> list[PairDecision]:
    policy = _strategy_policy(strategy, settings)
    decisions: list[PairDecision] = []
    for index in range(len(scores.cases)):
        if policy is None:
            decisions.append(_single_decision(scores.full[index], temperature, threshold))
            continue
        # A sub-policy only sees windows no wider than its own limit; every
        # such window is already scored in the shared cache, in ranked order.
        eligible = [
            score
            for window, score in zip(
                scores.windows[index], scores.window_scores[index], strict=True
            )
            if window.sentence_last - window.sentence_first < policy.max_window_sentences
        ]
        decisions.append(aggregate(eligible[: policy.max_candidates], temperature, threshold))
    return decisions


def _rows(
    scores: SplitScores,
    strategy: str,
    temperature: float,
    threshold: float | None,
    settings: dict[str, Any],
) -> list[tuple[PairDecision, str]]:
    decisions = _decide(scores, strategy, temperature, threshold, settings)
    return [(decision, case.label) for decision, case in zip(decisions, scores.cases, strict=True)]


def _strategy_grid(settings: dict[str, Any]) -> list[str]:
    selection = settings["selection"]
    strategies = [FULL_PASSAGE, SINGLE_SENTENCE]
    for size in selection["window_sentence_grid"]:
        for candidates in selection["candidate_grid"]:
            strategies.append(f"{size}:{candidates}")
    return strategies


def _score_split(model: Any, cases: Sequence[Case], settings: dict[str, Any]) -> SplitScores:
    scores = SplitScores(cases)
    scores.score(model, settings)
    return scores


def calibrate(device: str = "auto") -> dict[str, Any]:
    """Score the calibration split once and choose the policy on it alone."""
    verifier = _verifier_policy()
    model = _model(verifier, device)
    settings = _settings()
    scores = _score_split(model, load_cases("calibration"), settings)
    criteria = settings["gate"]
    grid = settings["threshold_grid"]
    low = float(grid["low"])
    high = float(grid["high"])
    steps = int(grid["steps"])
    thresholds = [low + (high - low) * step / (steps - 1) for step in range(steps)]

    comparison: dict[str, Any] = {}
    best: dict[str, Any] = {}
    for strategy in _strategy_grid(settings):
        feasible: list[float] = []
        best_recall: tuple[float, float] | None = None
        for threshold in thresholds:
            rows = _rows(scores, strategy, verifier.temperature, threshold, settings)
            counts = gate_rows(rows)
            if not meets_gate(counts, criteria):
                feasible.append(threshold)
                recall = supported_recall(counts)
                if recall is not None and (best_recall is None or recall > best_recall[0]):
                    best_recall = (recall, threshold)
        entry: dict[str, Any] = {
            "role": "comparator" if _is_baseline(strategy) else "deployable",
            "feasible_thresholds": feasible,
        }
        if best_recall is not None:
            recall, threshold = best_recall
            counts = gate_rows(_rows(scores, strategy, verifier.temperature, threshold, settings))
            entry.update(
                {
                    "threshold": threshold,
                    "supported_recall": recall,
                    "gate_counts": counts,
                }
            )
        comparison[strategy] = entry
        if _is_baseline(strategy) or best_recall is None:
            # Baselines never become the deployable policy: they only measure
            # what full passages and single sentences achieve on the same
            # calibration pairs at their own feasible thresholds.
            continue
        recall, threshold = best_recall
        # Ties prefer the smaller strategy label, then the higher threshold.
        candidate_key = (recall, -len(strategy), threshold)
        if not best or candidate_key > best["key"]:
            best = {
                "key": candidate_key,
                "strategy": strategy,
                "threshold": threshold,
                "supported_recall": recall,
                "gate_counts": entry["gate_counts"],
            }
    comparators: dict[str, Any] = {
        name: {
            "available": "threshold" in comparison[name],
            "threshold": comparison[name].get("threshold"),
            "supported_recall": comparison[name].get("supported_recall"),
        }
        for name in BASELINES
    }
    report: dict[str, Any]
    if not best:
        report = {
            "policy_version": CONVERSATION_POLICY_VERSION,
            "chosen": None,
            "reason": "no_feasible_calibration_policy",
            "comparators": comparators,
            "comparison": comparison,
            "device": _environment_record(device),
        }
    else:
        best.pop("key")
        policy = _aggregation_policy(best["strategy"], best["threshold"], settings)
        report = {
            "policy_version": CONVERSATION_POLICY_VERSION,
            "chosen": {**best, "policy": policy.to_record()},
            "comparators": comparators,
            "comparison": comparison,
            "verifier": {
                "checkpoint": str(verifier.checkpoint),
                "checkpoint_revision": directory_revision(verifier.checkpoint),
                "model_version": verifier.model_version,
                "temperature": verifier.temperature,
            },
            "device": _environment_record(device),
        }
    write_json(CALIBRATION_REPORT, report)
    return report


def _aggregation_policy(
    strategy: str, threshold: float, settings: dict[str, Any]
) -> AggregationPolicy:
    policy = _strategy_policy(strategy, settings)
    if policy is None:
        raise ConversationError("the chosen strategy cannot be the full-passage baseline")
    return AggregationPolicy(policy, threshold)


def _exclusive_create(path: Path, content: str) -> None:
    """Create ``path`` with ``content`` only if it does not already exist.

    Corrections r02, finding 2: run creation and the single-use scoring claim
    must be atomic and exclusive, so overlapping attempts can never both
    proceed and existing evidence is never overwritten.
    """
    import os

    try:
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise ConversationError(
            f"{path.name} already exists; refusing to overwrite existing evidence"
        ) from None
    try:
        os.write(handle, content.encode("utf-8"))
    finally:
        os.close(handle)


def _atomic_write_json(path: Path, document: dict[str, Any]) -> None:
    """Write JSON via a temporary file and an atomic rename."""
    import os

    temporary = path.with_name(path.name + ".writing")
    write_json(temporary, document)
    os.replace(temporary, path)


def freeze() -> dict[str, Any]:
    """Freeze the manifest and take the single-use lock before the test run.

    Corrections r02, finding 2: the existing manifest and both locks are
    checked before anything is written, so a changed calibration or a
    repeated or overlapping attempt can never overwrite prior evidence.
    A fresh run namespace is reserved exclusively before artifacts are
    produced, and the reservation is finalized with the manifest hash.
    """
    if MANIFEST.is_file():
        raise ConversationError("a run manifest already exists; runs are never overwritten")
    if LOCK.exists() or SCORED_LOCK.exists():
        raise ConversationError("the held-out test run already happened; it runs once")
    if not CALIBRATION_REPORT.is_file():
        raise ConversationError("run calibrate first; no calibration report exists")
    calibration = read_json(CALIBRATION_REPORT)
    if calibration.get("chosen") is None:
        raise ConversationError(
            "no feasible policy was found on calibration; the test run stays frozen"
        )
    verifier = _verifier_policy()
    comparators = calibration.get("comparators")
    if not isinstance(comparators, dict) or set(comparators) != set(BASELINES):
        raise ConversationError(
            "the calibration report lacks frozen comparator settings; calibrate again"
        )
    manifest = {
        "policy_version": CONVERSATION_POLICY_VERSION,
        "inputs": frozen_inputs(verifier.checkpoint),
        "policy": calibration["chosen"]["policy"],
        "comparators": comparators,
        "calibration_report_sha256": file_sha256(CALIBRATION_REPORT),
    }
    # Atomically reserve the run namespace before producing artifacts.
    _exclusive_create(LOCK, "reserved\n")
    try:
        _atomic_write_json(MANIFEST, manifest)
        digest = file_sha256(MANIFEST)
    except BaseException:
        # Remove only our own unfinalized reservation; completed runs and
        # their evidence are never touched.
        if LOCK.is_file() and LOCK.read_text(encoding="utf-8") == "reserved\n":
            LOCK.unlink()
        raise
    # Finalize the reservation with the manifest hash.
    LOCK.write_text(digest + "\n", encoding="utf-8")
    return manifest


def eval_test(device: str = "auto") -> dict[str, Any]:
    """Score the untouched test split once under the frozen policy.

    Corrections r02, finding 2: the single-use scoring claim is an atomic
    exclusive create, so overlapping attempts cannot both score the
    held-out split.
    """
    if not LOCK.is_file() or not MANIFEST.is_file():
        raise ConversationError("freeze the run before evaluating the test split")
    manifest = read_json(MANIFEST)
    if LOCK.read_text(encoding="utf-8").strip() != file_sha256(MANIFEST):
        raise ConversationError("the manifest changed after the freeze")
    if SCORED_LOCK.exists():
        raise ConversationError("the held-out test split was already scored; it runs once")
    verifier = _verifier_policy()
    if frozen_inputs(verifier.checkpoint) != manifest["inputs"]:
        raise ConversationError("frozen inputs changed; refuse to score the test split")
    # Atomic exclusive scoring claim before any scoring work.
    _exclusive_create(SCORED_LOCK, file_sha256(MANIFEST) + "\n")
    record = manifest["policy"]
    policy = AggregationPolicy(
        SelectionPolicy(
            max_window_sentences=int(record["max_window_sentences"]),
            max_window_code_points=int(record["max_window_code_points"]),
            max_candidates=int(record["max_candidates"]),
        ),
        record.get("threshold"),
    )
    model = _model(verifier, device)
    settings = _settings()
    scores = _score_split(model, load_cases("test"), settings)
    strategy = f"{policy.selection.max_window_sentences}:{policy.selection.max_candidates}"

    comparators = manifest.get("comparators")
    if not isinstance(comparators, dict) or set(comparators) != set(BASELINES):
        raise ConversationError("the frozen manifest lacks comparator settings; freeze again")

    def _measured_rows(name: str) -> list[tuple[PairDecision, str]] | None:
        """A baseline scored at its frozen calibration threshold, or None.

        ``None`` means the baseline found no feasible calibration threshold:
        its support gate was never enabled, so any zero-approval counts would
        describe the disabled policy rather than measured discrimination.
        """
        comparator = comparators[name]
        if comparator.get("available") is not True or comparator.get("threshold") is None:
            return None
        return _rows(scores, name, verifier.temperature, float(comparator["threshold"]), settings)

    def _arm_counts(name: str) -> dict[str, Any]:
        rows = _measured_rows(name)
        if rows is None:
            return {"status": "comparator_unavailable"}
        return gate_rows(rows)

    window_rows = _rows(scores, strategy, verifier.temperature, policy.threshold, settings)
    full_rows = _measured_rows(FULL_PASSAGE)
    single_rows = _measured_rows(SINGLE_SENTENCE)
    window_counts = gate_rows(window_rows)
    full_counts = _arm_counts(FULL_PASSAGE)
    single_counts = _arm_counts(SINGLE_SENTENCE)
    criteria = settings["gate"]

    reasons: list[str] = []
    if policy.threshold is None:
        reasons.append("no_feasible_calibration_threshold")
    reasons.extend(f"test_{name}" for name in meets_gate(window_counts, criteria))
    mandatory_approved = [
        case.case_id
        for index, case in enumerate(scores.cases)
        if case.mandatory and window_rows[index][0].decision == "approved"
    ]
    if mandatory_approved:
        reasons.append("mandatory_controls_approved")
    window_recall = supported_recall(window_counts)
    if full_rows is None:
        # The required baseline evidence is missing: the recall improvement
        # requirement cannot be established from a disabled comparator.
        reasons.append("full_passage_baseline_unavailable")
        full_recall = None
    else:
        full_recall = supported_recall(gate_rows(full_rows))
        if window_recall is None or full_recall is None or window_recall <= full_recall:
            reasons.append("supported_recall_not_improved_over_full_passage")
    single_recall = None if single_rows is None else supported_recall(gate_rows(single_rows))

    adopted = not reasons
    outcome = {
        "policy_version": CONVERSATION_POLICY_VERSION,
        "adopted": adopted,
        "reasons": reasons,
        "policy": record,
        "verifier": {
            "checkpoint": str(verifier.checkpoint),
            "checkpoint_revision": directory_revision(verifier.checkpoint),
            "model_version": verifier.model_version,
            "temperature": verifier.temperature,
        },
        "counts": {
            FULL_PASSAGE: full_counts,
            SINGLE_SENTENCE: single_counts,
            "window_policy": window_counts,
        },
        "supported_recall": {
            FULL_PASSAGE: full_recall,
            SINGLE_SENTENCE: single_recall,
            "window_policy": window_recall,
        },
        "mandatory": {
            "total": sum(case.mandatory for case in scores.cases),
            "approved": mandatory_approved,
        },
        "per_length": _per_length(window_rows, scores.cases),
        "missed_support": _missed_support(window_rows, scores.cases),
        "device": _environment_record(device),
    }
    write_json(TEST_REPORT, outcome)
    if adopted:
        write_json(
            ADOPTION,
            {
                "adopted": True,
                "policy_version": CONVERSATION_POLICY_VERSION,
                "policy": record,
                "threshold": policy.threshold,
                "report_sha256": file_sha256(TEST_REPORT),
            },
        )
    return outcome


def _per_length(
    rows: Sequence[tuple[PairDecision, str]], cases: Sequence[Case]
) -> dict[str, dict[str, int]]:
    buckets: dict[str, list[tuple[PairDecision, str]]] = {"short": [], "medium": [], "long": []}
    for (decision, gold), case in zip(rows, cases, strict=True):
        length = len(case.passage)
        bucket = "short" if length < 500 else "medium" if length < 750 else "long"
        buckets[bucket].append((decision, gold))
    return {name: gate_rows(items) for name, items in buckets.items()}


def _missed_support(rows: Sequence[tuple[PairDecision, str]], cases: Sequence[Case]) -> list[str]:
    return [
        case.case_id
        for (decision, gold), case in zip(rows, cases, strict=True)
        if gold == SUPPORTED and decision.decision != "approved"
    ]


__all__ = [
    "ADOPTION",
    "CALIBRATION_REPORT",
    "DATA_ROOT",
    "MANIFEST",
    "TEST_REPORT",
    "calibrate",
    "eval_test",
    "freeze",
]
