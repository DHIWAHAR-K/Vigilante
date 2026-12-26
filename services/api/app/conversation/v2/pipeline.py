"""Guarded v2 stages and the offline synthetic rehearsal.

Every real action requires an explicit stage selection on the command
line, approved inputs, a valid backup receipt and stage-specific
authorization (one environment variable per stage). Real model
inference is not authorized in Stage A: calibration and evaluation
refuse any run whose manifest is not synthetic. The rehearsal runs the
whole chain on disposable synthetic directories and exercises every
failure mode the specification lists.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from app.conversation import ConversationError
from app.conversation.aggregation import (
    PairDecision,
    SelectionPolicy,
    aggregate,
    gate_rows,
    meets_gate,
    passage_windows,
    select_candidates,
    supported_recall,
)
from app.conversation.alignment import Window
from app.conversation.v2 import V2_SUITE_VERSION, backup
from app.conversation.v2.authoring import (
    V2Case,
    cases_from_document,
    check_disjoint,
    check_partitions_disjoint,
    digests_for_signoff,
    exclusion_inventory,
    label_balances,
    synthetic_calibration_cases,
    synthetic_test_cases,
    validate_freeze_readiness,
    verify_signoff,
)
from app.conversation.v2.backup import (
    backup_and_verify,
    require_receipt,
    validate_destination,
    write_receipt,
)
from app.conversation.v2.candidate import select_candidate_windows
from app.conversation.v2.runroot import ResearchRun
from app.neural_ranking.settings import read_json
from app.retrieval.corpus import canonical_json
from app.verification import LABELS
from app.verification.policy import Scored

AUTHORIZATION_ENVS = {
    "freeze": "VIGILANTE_V2_AUTHORIZE_FREEZE",
    "calibration": "VIGILANTE_V2_AUTHORIZE_CALIBRATION",
    "evaluation": "VIGILANTE_V2_AUTHORIZE_EVALUATION",
    "trace-export": "VIGILANTE_V2_AUTHORIZE_TRACE_EXPORT",
    "label-import": "VIGILANTE_V2_AUTHORIZE_LABEL_IMPORT",
}

REPO_ROOT = Path(__file__).resolve().parents[5]
CONVERSATION_SETTINGS = REPO_ROOT / "benchmarks" / "conversation" / "settings.json"
LOCK_FILE = REPO_ROOT / "services" / "api" / "uv.lock"

SYNTHETIC_REVISION = "synthetic-test-only"
SYNTHETIC_TEMPERATURE = 1.0
SYNTHETIC_SEED = 0
SYNTHETIC_THRESHOLD = 0.7
SYNTHETIC_MINIMUM_PER_LABEL = 3
REAL_MINIMUM_PER_LABEL = 40


def require_authorization(stage: str) -> None:
    """Stage-specific authorization; nothing is enabled by default."""
    variable = AUTHORIZATION_ENVS[stage]
    if os.environ.get(variable) != "1":
        raise ConversationError(
            f"stage {stage!r} is not authorized; set {variable}=1 for an explicit, "
            "single-stage authorization"
        )


def _repo_facts() -> dict[str, str]:
    """Code revision, settings and dependency digests for real manifests."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise ConversationError(
            "cannot establish the code revision for a real run manifest"
        ) from error
    if not (CONVERSATION_SETTINGS.is_file() and LOCK_FILE.is_file()):
        raise ConversationError("cannot establish the settings and dependency digests")
    return {
        "code_revision": revision,
        "settings_sha256": _file_digest(CONVERSATION_SETTINGS),
        "dependencies_sha256": _file_digest(LOCK_FILE),
    }


def _file_digest(path: Path) -> str:
    from app.neural_ranking.settings import file_sha256

    return file_sha256(path)


def research_manifest(
    run_id: str,
    calibration: list[V2Case],
    test: list[V2Case],
    signoff: dict[str, Any],
) -> dict[str, Any]:
    """The immutable manifest for a real (non-synthetic) run."""
    facts = _repo_facts()
    digests = digests_for_signoff(calibration + test)
    return {
        "run_id": run_id,
        "suite_version": V2_SUITE_VERSION,
        "split": "calibration+test",
        "inputs": [
            {"name": "calibration-cases", "sha256": _cases_digest(calibration)},
            {"name": "test-cases", "sha256": _cases_digest(test)},
            {"name": "signoff", "sha256": _document_digest(signoff)},
        ],
        "labels_sha256": digests["labels_sha256"],
        "code_revision": facts["code_revision"],
        "generator_revision": SYNTHETIC_REVISION,  # replaced when Stage B approves a model
        "verifier_revision": SYNTHETIC_REVISION,  # replaced when Stage B approves a model
        "verifier_temperature": SYNTHETIC_TEMPERATURE,
        "settings_sha256": facts["settings_sha256"],
        "prompts_sha256": digests["reference_facts_sha256"],
        "seed": SYNTHETIC_SEED,
        "environment": {
            "python": sys.version.split()[0],
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "dependencies_sha256": facts["dependencies_sha256"],
        "synthetic": False,
    }


def synthetic_manifest(
    run_id: str, calibration: list[V2Case], test: list[V2Case]
) -> dict[str, Any]:
    """The manifest for offline rehearsals; never a research claim."""
    digests = digests_for_signoff(calibration + test)
    return {
        "run_id": run_id,
        "suite_version": V2_SUITE_VERSION,
        "split": "calibration+test",
        "inputs": [
            {"name": "synthetic-calibration-cases", "sha256": _cases_digest(calibration)},
            {"name": "synthetic-test-cases", "sha256": _cases_digest(test)},
        ],
        "labels_sha256": digests["labels_sha256"],
        "code_revision": SYNTHETIC_REVISION,
        "generator_revision": SYNTHETIC_REVISION,
        "verifier_revision": SYNTHETIC_REVISION,
        "verifier_temperature": SYNTHETIC_TEMPERATURE,
        "settings_sha256": SYNTHETIC_REVISION,
        "prompts_sha256": SYNTHETIC_REVISION,
        "seed": SYNTHETIC_SEED,
        "environment": {"python": sys.version.split()[0], "machine": "synthetic"},
        "dependencies_sha256": SYNTHETIC_REVISION,
        "synthetic": True,
    }


def _cases_digest(cases: list[V2Case]) -> str:
    payload = [
        {
            "id": case.case_id,
            "family": case.family,
            "label": case.label,
            "category": case.category,
            "claim": case.claim,
            "rationale": case.rationale,
            "evidence_start": case.evidence_start,
            "evidence_end": case.evidence_end,
            "passage_sha256": hashlib.sha256(case.passage.encode("utf-8")).hexdigest(),
        }
        for case in cases
    ]
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _document_digest(document: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()


def _bundle_bytes(split: str, cases: list[V2Case]) -> bytes:
    """The canonical serialized form of one authored bundle."""
    document = {
        "version": V2_SUITE_VERSION,
        "split": split,
        "cases": [
            {
                "id": case.case_id,
                "family": case.family,
                "label": case.label,
                "category": case.category,
                "claim": case.claim,
                "passage": case.passage,
                "rationale": case.rationale,
                "evidence_start": case.evidence_start,
                "evidence_end": case.evidence_end,
                "mandatory_wrong_date": case.mandatory_wrong_date,
                "mandatory_negation": case.mandatory_negation,
            }
            for case in cases
        ],
    }
    return (canonical_json(document) + "\n").encode("utf-8")


def freeze(
    root: Path,
    run_id: str,
    calibration: list[V2Case],
    test: list[V2Case],
    signoff: dict[str, Any],
    *,
    backup_destination: Path,
    scratch: Path,
    manifest: dict[str, Any] | None = None,
) -> ResearchRun:
    """Reserve a run, freeze the authored material and back it up.

    Requires stage authorization, disjoint and independent calibration
    and test bundles, freeze readiness and a matching human sign-off;
    fails closed on every mismatch. The canonical inputs and sign-off
    are snapshotted privately inside the run so the backup protects the
    data the stages actually consume (corrections r01, finding 2).
    """
    require_authorization("freeze")
    inventory = exclusion_inventory()
    check_disjoint(calibration, inventory)
    check_disjoint(test, inventory)
    check_partitions_disjoint(calibration, test)
    document = (
        manifest if manifest is not None else research_manifest(run_id, calibration, test, signoff)
    )
    if document.get("run_id") != run_id:
        raise ConversationError("the manifest names a different run id")
    minimum = SYNTHETIC_MINIMUM_PER_LABEL if document.get("synthetic") else REAL_MINIMUM_PER_LABEL
    validate_freeze_readiness(calibration, minimum_per_label=minimum)
    validate_freeze_readiness(test, minimum_per_label=minimum)
    reviewer = verify_signoff(signoff, calibration + test)
    run = ResearchRun.create(root, run_id, document)
    run.reserve_stage("freeze")
    snapshot = run.write_snapshot(
        "frozen",
        {
            "calibration.json": _bundle_bytes("calibration", calibration),
            "test.json": _bundle_bytes("test", test),
            "signoff.json": (canonical_json(signoff) + "\n").encode("utf-8"),
        },
    )
    run.complete_stage(
        "freeze",
        {
            "reviewer": reviewer,
            "calibration_case_count": len(calibration),
            "test_case_count": len(test),
            "cases_sha256": _cases_digest(calibration + test),
            "signoff_sha256": _document_digest(signoff),
            "labels": label_balances(calibration + test),
            "snapshot": snapshot,
        },
    )
    receipt = backup_and_verify(run.path, backup_destination / run_id, scratch / run_id)
    write_receipt(run, "freeze", receipt)
    return run


def _load_cases_for_run(run: ResearchRun, stage: str) -> list[V2Case]:
    """Load the bundle one stage consumes, from the verified snapshot.

    Corrections r01: calibration reads the calibration bundle and
    evaluation reads the independent test bundle; both are verified
    against the digests frozen at the freeze stage before use, so the
    stages consume exactly what was backed up.
    """
    manifest = run.manifest()
    if not manifest.get("synthetic"):
        raise ConversationError(
            "real calibration and evaluation require Stage B approval of exact "
            "model revisions; real inference is not authorized in Stage A"
        )
    record = run.require_stage("freeze")
    snapshot: dict[str, str] = record["snapshot"]
    run.verify_snapshot("frozen", snapshot)
    bundle_name = "calibration" if stage == "calibration" else "test"
    expected = next(
        (
            item["sha256"]
            for item in manifest["inputs"]
            if item["name"].endswith(f"{bundle_name}-cases")
        ),
        None,
    )
    payload = run.snapshot_bytes("frozen", f"{bundle_name}.json")
    document = json.loads(payload)
    cases = cases_from_document(document, f"run snapshot {bundle_name}")
    if expected is not None and _cases_digest(cases) != expected:
        raise ConversationError("the frozen cases drifted from the manifest")
    return cases


def _fake_scored(case: V2Case, window: Window, fault_ids: set[str]) -> Scored:
    """Deterministic offline scoring: no model is involved.

    A window covering the case's evidence span carries the case's gold
    label; any other window reads as insufficient. Injected faults have
    no model output and stay unavailable.
    """
    if case.case_id in fault_ids:
        return Scored(None, reason="synthetic_fault")
    covers = window.source_start <= case.evidence_start and window.source_end >= case.evidence_end
    label = case.label if covers else "insufficient"
    logits = [0.0, 0.0, 0.0]
    logits[LABELS.index(label)] = 8.0
    return Scored(tuple(logits), None)


def _decide(
    cases: list[V2Case], policy: SelectionPolicy, fault_ids: set[str], *, candidate: bool
) -> list[tuple[str, PairDecision]]:
    """Aggregate one decision per case under one selection policy."""
    results: list[tuple[str, PairDecision]] = []
    for case in cases:
        windows = passage_windows(case.passage, policy)
        if candidate:
            selected = list(select_candidate_windows(case.claim, windows, policy).selected)
        else:
            selected = list(select_candidates(case.claim, windows, policy))
        scored = [_fake_scored(case, window, fault_ids) for window in selected]
        results.append(
            (case.case_id, aggregate(scored, SYNTHETIC_TEMPERATURE, SYNTHETIC_THRESHOLD))
        )
    return results


def _phase06_policy() -> SelectionPolicy:
    return SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4)


def calibrate(
    root: Path,
    run_id: str,
    *,
    backup_destination: Path,
    scratch: Path,
    fault_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Synthetic calibration on the frozen cases; real runs refuse."""
    require_authorization("calibration")
    run = ResearchRun.open(root, run_id)
    run.require_stage("freeze")
    require_receipt(run, "freeze")
    cases = _load_cases_for_run(run, "calibration")
    run.reserve_stage("calibration")
    decisions = _decide(cases, _phase06_policy(), fault_ids or set(), candidate=True)
    rows = [
        (decision, next(case.label for case in cases if case.case_id == case_id))
        for case_id, decision in decisions
    ]
    counts = gate_rows(rows)
    criteria = read_json(CONVERSATION_SETTINGS)["gate"]
    failures = meets_gate(counts, criteria)
    recall = supported_recall(counts)
    for case_id, decision in decisions:
        run.record_turn(
            {
                "turn_id": f"calibration:{case_id}",
                "case_id": case_id,
                "stage": "calibration",
                "decision": decision.decision,
                "reason": decision.reason,
            }
        )
    run.write_summary(
        "calibration",
        {
            "case_count": len(cases),
            "counts": counts,
            "gate_failures": failures,
            "supported_recall": recall,
            "threshold": SYNTHETIC_THRESHOLD,
            "synthetic": True,
        },
    )
    run.complete_stage(
        "calibration",
        {
            "case_count": len(cases),
            "counts": counts,
            "gate_failures": failures,
            "supported_recall": recall,
            "threshold": SYNTHETIC_THRESHOLD,
        },
    )
    receipt = backup_and_verify(
        run.path, backup_destination / f"{run_id}-calibration", scratch / f"{run_id}-calibration"
    )
    write_receipt(run, "calibration", receipt)
    return {"counts": counts, "gate_failures": failures, "supported_recall": recall}


def evaluate(
    root: Path,
    run_id: str,
    *,
    backup_destination: Path,
    scratch: Path,
    fault_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Paired synthetic evaluation of the unchanged Phase 06 policy and the
    candidate on identical cases; real runs refuse."""
    require_authorization("evaluation")
    run = ResearchRun.open(root, run_id)
    run.require_stage("calibration")
    require_receipt(run, "calibration")
    cases = _load_cases_for_run(run, "evaluation")
    run.reserve_stage("evaluation")
    faults = fault_ids or set()
    paired: list[dict[str, Any]] = []
    for case in cases:
        windows = passage_windows(case.passage, _phase06_policy())
        phase06_selection = select_candidates(case.claim, windows, _phase06_policy())
        candidate_selection = select_candidate_windows(case.claim, windows, _phase06_policy())
        phase06_decision = aggregate(
            [_fake_scored(case, window, faults) for window in phase06_selection],
            SYNTHETIC_TEMPERATURE,
            SYNTHETIC_THRESHOLD,
        )
        candidate_decision = aggregate(
            [_fake_scored(case, window, faults) for window in candidate_selection.selected],
            SYNTHETIC_TEMPERATURE,
            SYNTHETIC_THRESHOLD,
        )
        paired.append(
            {
                "case_id": case.case_id,
                "gold": case.label,
                "phase06": [phase06_decision.decision, phase06_decision.reason],
                "candidate": [candidate_decision.decision, candidate_decision.reason],
            }
        )
        run.record_turn(
            {
                "turn_id": f"evaluation:{case.case_id}",
                "case_id": case.case_id,
                "stage": "evaluation",
                "phase06": [phase06_decision.decision, phase06_decision.reason],
                "candidate": [candidate_decision.decision, candidate_decision.reason],
                "gold": case.label,
            }
        )
    report = _paired_report(paired)
    run.write_summary("evaluation", report["summary"])
    # Corrections r01, finding 2: the export must cover exactly these
    # turns; anything removed or changed afterwards refuses.
    evaluation_turn_ids = sorted(f"evaluation:{case.case_id}" for case in cases)
    turns_digest = hashlib.sha256((run.raw_path / "turns.ndjson").read_bytes()).hexdigest()
    run.complete_stage(
        "evaluation",
        {
            **report["stage_record"],
            "evaluation_turn_ids": evaluation_turn_ids,
            "turns_sha256": turns_digest,
        },
    )
    receipt = backup_and_verify(
        run.path, backup_destination / f"{run_id}-evaluation", scratch / f"{run_id}-evaluation"
    )
    write_receipt(run, "evaluation", receipt)
    return report


def _paired_report(paired: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts for both policies, derived from decisions; zero denominators
    are N/A, never passes. The full-passage baseline stays unavailable in
    Stage A, so no gain or adoption claim is possible."""

    def counts_for(policy: str) -> dict[str, Any]:
        rows = [(PairDecision(pair[policy][0], pair[policy][1]), pair["gold"]) for pair in paired]
        gate = gate_rows(rows)
        return {"counts": gate, "supported_recall": supported_recall(gate)}

    summary = {
        "case_count": len(paired),
        "phase06": counts_for("phase06"),
        "candidate": counts_for("candidate"),
        "full_passage_baseline": {"status": "comparator_unavailable"},
        "adoption_claim": False,
        "synthetic": True,
    }
    stage_record = {
        "case_count": len(paired),
        "unavailable": {
            "phase06": sum(pair["phase06"][0] == "unavailable" for pair in paired),
            "candidate": sum(pair["candidate"][0] == "unavailable" for pair in paired),
        },
        "adoption_claim": False,
    }
    return {"summary": summary, "stage_record": stage_record}


def _session_for(case_id: str) -> str:
    """Deterministic session assignment; families never share a session."""
    family = case_id.rsplit("-", 1)[0]
    return f"session-{hashlib.sha256(family.encode('utf-8')).hexdigest()[:8]}"


def validate_session_isolation(records: list[dict[str, Any]]) -> None:
    """One session never spans two families, and no family spans sessions.

    Records carry the session id they were assigned, so a cross-session
    merge of exported material is caught here.
    """
    by_session: dict[str, set[str]] = {}
    by_family: dict[str, set[str]] = {}
    for record in records:
        session = record["session_id"]
        family = record["case_id"].rsplit("-", 1)[0]
        by_session.setdefault(session, set()).add(family)
        by_family.setdefault(family, set()).add(session)
    for session, families in by_session.items():
        if len(families) > 1:
            raise ConversationError(f"session {session} spans multiple families")
    for family, sessions in by_family.items():
        if len(sessions) > 1:
            raise ConversationError(f"family {family} spans multiple sessions")


def export_traces(
    root: Path,
    run_id: str,
    *,
    backup_destination: Path,
    scratch: Path,
) -> dict[str, Any]:
    """Export paired trace records for human review.

    Records are written once each, stay inside their session, and mark
    unverifiable turns explicitly. Raw text stays private; the summary
    carries IDs, decisions and reasons only.
    """
    require_authorization("trace-export")
    run = ResearchRun.open(root, run_id)
    evaluation = run.require_stage("evaluation")
    require_receipt(run, "evaluation")
    # Corrections r01, finding 2: the turns must be exactly the ones the
    # evaluation stage froze; removed or changed rows refuse before any
    # downstream write.
    turns_path = run.raw_path / "turns.ndjson"
    current_digest = hashlib.sha256(turns_path.read_bytes()).hexdigest()
    if current_digest != evaluation.get("turns_sha256"):
        raise ConversationError(
            "the evaluation turns changed after the evaluation stage; export blocked"
        )
    turns = [turn for turn in run.read_turns() if turn.get("stage") == "evaluation"]
    current_ids = sorted(turn["turn_id"] for turn in turns)
    if current_ids != evaluation.get("evaluation_turn_ids"):
        raise ConversationError(
            "the evaluation turns do not match the frozen expectations; export blocked"
        )
    if not turns:
        raise ConversationError("no evaluation turns to export")
    run.reserve_stage("trace-export")
    seen: set[str] = set()
    traces: list[dict[str, Any]] = []
    for turn in turns:
        trace_id = f"trace-{turn['turn_id']}"
        if trace_id in seen:
            raise ConversationError(f"trace {trace_id} was already exported")
        seen.add(trace_id)
        traces.append(
            {
                "trace_id": trace_id,
                "session_id": _session_for(turn["case_id"]),
                "case_id": turn["case_id"],
                "expected_disposition": turn.get("gold"),
                "phase06": turn["phase06"],
                "candidate": turn["candidate"],
                "unverifiable": turn["phase06"][0] == "unavailable"
                or turn["candidate"][0] == "unavailable",
            }
        )
    validate_session_isolation(traces)
    sessions = {trace["session_id"] for trace in traces}
    if len(sessions) < 2:
        raise ConversationError("paired traces must cover more than one session")
    run.write_summary(
        "paired-traces",
        {
            "trace_count": len(traces),
            "session_count": len(sessions),
            "sessions": sorted(sessions),
            "unverifiable_count": sum(trace["unverifiable"] for trace in traces),
        },
    )
    run.complete_stage(
        "trace-export",
        {"trace_count": len(traces), "session_count": len(sessions)},
    )
    receipt = backup_and_verify(
        run.path, backup_destination / f"{run_id}-traces", scratch / f"{run_id}-traces"
    )
    write_receipt(run, "trace-export", receipt)
    return {"trace_count": len(traces), "sessions": sorted(sessions)}


def import_labels(
    root: Path,
    run_id: str,
    labels: dict[str, Any],
    *,
    backup_destination: Path,
    scratch: Path,
) -> dict[str, Any]:
    """Import human labels over the exported traces; missing labels block."""
    require_authorization("label-import")
    run = ResearchRun.open(root, run_id)
    run.require_stage("trace-export")
    require_receipt(run, "trace-export")
    expected_ids = {
        f"trace-evaluation:{turn['case_id']}"
        for turn in run.read_turns()
        if turn.get("stage") == "evaluation"
    }
    entries = labels.get("labels")
    if not isinstance(entries, list):
        raise ConversationError("the label document lacks a labels list")
    reviewer = labels.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ConversationError("human labels require a reviewer of record")
    covered: set[str] = set()
    correct = 0
    adjudicated = 0
    for entry in entries:
        trace_id = entry.get("trace_id")
        if trace_id in covered:
            raise ConversationError(f"trace {trace_id} is labeled twice")
        covered.add(trace_id)
        if trace_id not in expected_ids:
            raise ConversationError(f"label for unknown trace {trace_id}")
        if not isinstance(entry.get("correct"), bool):
            raise ConversationError(f"label for {trace_id} lacks a boolean correctness")
        correct += entry["correct"]
        adjudicated += bool(entry.get("adjudicated", False))
    missing = expected_ids - covered
    if missing:
        raise ConversationError(f"traces without labels block conclusions: {sorted(missing)}")
    run.reserve_stage("label-import")
    run.write_summary(
        "human-labels",
        {
            "reviewed": len(covered),
            "correct": correct,
            "incorrect": len(covered) - correct,
            "adjudicated": adjudicated,
            "reviewer": reviewer,
        },
    )
    run.complete_stage("label-import", {"reviewed": len(covered), "correct": correct})
    receipt = backup_and_verify(
        run.path, backup_destination / f"{run_id}-labels", scratch / f"{run_id}-labels"
    )
    write_receipt(run, "label-import", receipt)
    return {"reviewed": len(covered), "correct": correct}


def preflight(root: Path, backup_destination: Path | None = None) -> dict[str, Any]:
    """Offline readiness checks; creates the run root if needed."""
    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            failures.append(name)

    if root.is_symlink():
        check("run-root-real", False, "the run root is a symlink")
    else:
        root.mkdir(parents=True, exist_ok=True)
        check("run-root-real", root.is_dir(), str(root))
    probe = root / ".preflight-probe"
    try:
        probe.write_text("probe", encoding="utf-8")
        probe.unlink()
        check("run-root-writable", True)
    except OSError as error:
        check("run-root-writable", False, str(error))
    try:
        facts = _repo_facts()
        check("code-revision", True, facts["code_revision"][:12])
    except ConversationError as error:
        check("code-revision", False, str(error))
    try:
        exclusion_inventory()
        check("exclusion-inventory", True, "prior sources present")
    except ConversationError as error:
        check("exclusion-inventory", False, str(error))
    destination = backup_destination or os.environ.get("VIGILANTE_V2_BACKUP_DEST")
    if destination is None:
        check(
            "backup-destination",
            False,
            "set VIGILANTE_V2_BACKUP_DEST or pass --backup-destination",
        )
    else:
        try:
            validate_destination(Path(destination), root)
            check("backup-destination", True, str(destination))
        except ConversationError as error:
            check("backup-destination", False, str(error))
    if failures:
        raise ConversationError(f"preflight failed: {', '.join(sorted(failures))}")
    return {"checks": checks, "ok": True}


def run_rehearsal(base: Path | None = None) -> dict[str, Any]:
    """The end-to-end synthetic rehearsal on disposable directories.

    Covers the full guarded chain and every failure mode the Stage A
    specification lists. Nothing here is research evidence.
    """
    import tempfile

    temporary = base if base is not None else Path(tempfile.mkdtemp(prefix="vigilante-v2-"))
    root = temporary / "runs"
    destination = temporary / "backups"
    scratch = temporary / "scratch"
    calibration = synthetic_calibration_cases()
    test = synthetic_test_cases()
    cases = calibration + test
    signoff = {
        "reviewer": "synthetic-rehearsal-owner",
        "approved": True,
        **digests_for_signoff(cases),
    }
    results: dict[str, Any] = {"base": str(temporary), "synthetic": True}

    saved = {name: os.environ.get(name) for name in AUTHORIZATION_ENVS.values()}
    for variable in AUTHORIZATION_ENVS.values():
        os.environ[variable] = "1"
    try:
        run = freeze(
            root,
            "rehearsal-01",
            calibration,
            test,
            signoff,
            backup_destination=destination,
            scratch=scratch,
            manifest=synthetic_manifest("rehearsal-01", calibration, test),
        )
        results["freeze"] = {"ok": True, "run": str(run.path)}
        calibration_report = calibrate(
            root, "rehearsal-01", backup_destination=destination, scratch=scratch
        )
        results["calibration"] = {"ok": True, "counts": calibration_report["counts"]}
        fault_ids = {"v2-smoke-bridge-3"}
        report = evaluate(
            root,
            "rehearsal-01",
            backup_destination=destination,
            scratch=scratch,
            fault_ids=fault_ids,
        )
        results["evaluation"] = {"ok": True, "summary": report["summary"]}
        # Unverifiable claims: the injected fault stays unavailable, never approved.
        evaluation_turns = [
            turn
            for turn in run.read_turns()
            if turn.get("stage") == "evaluation" and turn["case_id"] in fault_ids
        ]
        if not evaluation_turns or any(
            turn["phase06"][0] != "unavailable" or turn["candidate"][0] != "unavailable"
            for turn in evaluation_turns
        ):
            raise ConversationError("the injected fault did not stay unavailable")
        results["unverifiable-claim-recorded"] = True
        exported = export_traces(
            root, "rehearsal-01", backup_destination=destination, scratch=scratch
        )
        results["trace-export"] = {"ok": True, **exported}
        # Session isolation holds on the exported material: every family
        # owns its own session, and no session spans two families.
        families = {case.case_id.rsplit("-", 1)[0] for case in test}
        if len(exported["sessions"]) != len(families):
            raise ConversationError("session isolation does not hold on the traces")
        results["session-isolation"] = True
        labels = {
            "reviewer": "synthetic-rehearsal-owner",
            "labels": [
                {
                    "trace_id": f"trace-evaluation:{case.case_id}",
                    "correct": case.label == "supported",
                    "adjudicated": case.mandatory,
                }
                for case in test
            ],
        }
        imported = import_labels(
            root, "rehearsal-01", labels, backup_destination=destination, scratch=scratch
        )
        results["label-import"] = {"ok": True, **imported}
        # Corrections r01, finding 2: the backup mirror alone restores the
        # consumed snapshot into empty scratch, verified by digest.
        restore_scratch = temporary / "restore-scratch" / "rehearsal-01"
        backup.restore(destination / "rehearsal-01", restore_scratch)
        snapshot = run.require_stage("freeze")["snapshot"]
        for file_name, digest in snapshot.items():
            restored = restore_scratch / "inputs" / "frozen" / file_name
            if hashlib.sha256(restored.read_bytes()).hexdigest() != digest:
                raise ConversationError("the restored snapshot does not match the freeze")
        results["restore-from-backup"] = {"ok": True, "files": len(snapshot)}
    finally:
        for variable, value in saved.items():
            if value is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = value

    results["failures"] = _negative_rehearsals(temporary, calibration, test, signoff)
    return results


def _negative_rehearsals(
    temporary: Path, calibration: list[V2Case], test: list[V2Case], signoff: dict[str, Any]
) -> dict[str, Any]:
    """Every failure mode refuses; each refusal is recorded, not raised."""
    failures: dict[str, Any] = {}
    root = temporary / "runs"
    destination = temporary / "backups"
    scratch = temporary / "scratch"

    def refuses(name: str, action: Any) -> None:
        try:
            action()
        except ConversationError as error:
            failures[name] = {"refused": True, "reason": str(error)}
            return
        raise ConversationError(f"rehearsal failure mode {name!r} did not refuse")

    def restore_env(name: str, value: str | None) -> None:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    saved_stage_envs = {
        name: os.environ.get(variable) for name, variable in AUTHORIZATION_ENVS.items()
    }
    os.environ[AUTHORIZATION_ENVS["freeze"]] = "1"
    try:
        # Duplicate run id.
        refuses(
            "duplicate-run-id",
            lambda: ResearchRun.create(
                root, "rehearsal-01", synthetic_manifest("rehearsal-01", calibration, test)
            ),
        )
        # Concurrent stage reservation on an already reserved stage.
        run = ResearchRun.open(root, "rehearsal-01")
        refuses("concurrent-stage-reservation", lambda: run.reserve_stage("calibration"))
        # Manifest tamper after the freeze.
        manifest_path = run.path / "manifest.json"
        original = manifest_path.read_bytes()
        try:
            manifest_path.write_bytes(original[:-3])
            refuses("manifest-tamper", run.manifest)
        finally:
            manifest_path.write_bytes(original)
        # Restore into non-empty scratch storage.
        busy = temporary / "busy-scratch"
        busy.mkdir()
        (busy / "occupied").write_text("x", encoding="utf-8")
        refuses(
            "restore-failure",
            lambda: backup_and_verify(run.path, destination / "bad", busy),
        )
        # A stage without authorization.
        restore_env(AUTHORIZATION_ENVS["freeze"], None)
        refuses(
            "unauthorized-freeze",
            lambda: freeze(
                root,
                "unauthorized-02",
                calibration,
                test,
                signoff,
                backup_destination=destination,
                scratch=scratch,
                manifest=synthetic_manifest("unauthorized-02", calibration, test),
            ),
        )
        restore_env(AUTHORIZATION_ENVS["freeze"], "1")
        # Leakage: a case reusing prior material refuses at the disjointness
        # check (claims, questions, passages, families or IDs).
        inventory = exclusion_inventory()
        any_text = next(iter(inventory["texts"]))
        from dataclasses import replace

        leaking = [replace(calibration[0], claim=any_text), *calibration[1:]]
        leaking_signoff = {
            "reviewer": "synthetic-rehearsal-owner",
            "approved": True,
            **digests_for_signoff(leaking + test),
        }
        refuses(
            "leakage",
            lambda: freeze(
                root,
                "leaky-03",
                leaking,
                test,
                leaking_signoff,
                backup_destination=destination,
                scratch=scratch,
                manifest=synthetic_manifest("leaky-03", leaking, test),
            ),
        )
        # Cross-partition reuse refuses: the test bundle reusing a
        # calibration family never freezes.
        shared = [replace(test[0], family=calibration[0].family), *test[1:]]
        shared_signoff = {
            "reviewer": "synthetic-rehearsal-owner",
            "approved": True,
            **digests_for_signoff(calibration + shared),
        }
        refuses(
            "partition-overlap",
            lambda: freeze(
                root,
                "shared-05",
                calibration,
                shared,
                shared_signoff,
                backup_destination=destination,
                scratch=scratch,
                manifest=synthetic_manifest("shared-05", calibration, shared),
            ),
        )
        # Removed and changed evaluation turns refuse the export.
        restore_env(AUTHORIZATION_ENVS["calibration"], "1")
        restore_env(AUTHORIZATION_ENVS["evaluation"], "1")
        tampered = freeze(
            root,
            "tamper-06",
            calibration,
            test,
            signoff,
            backup_destination=destination,
            scratch=scratch,
            manifest=synthetic_manifest("tamper-06", calibration, test),
        )
        calibrate(root, "tamper-06", backup_destination=destination, scratch=scratch)
        evaluate(root, "tamper-06", backup_destination=destination, scratch=scratch)
        turns_path = tampered.raw_path / "turns.ndjson"
        original_turns = turns_path.read_text(encoding="utf-8")
        removed_line = next(line for line in original_turns.splitlines() if '"evaluation:' in line)
        turns_path.write_text(original_turns.replace(removed_line + "\n", ""), encoding="utf-8")
        restore_env(AUTHORIZATION_ENVS["trace-export"], "1")
        refuses(
            "removed-turn",
            lambda: export_traces(
                root, "tamper-06", backup_destination=destination, scratch=scratch
            ),
        )
        turns_path.write_text(
            original_turns.replace('"stage":"evaluation"', '"stage":"evaluation "'),
            encoding="utf-8",
        )
        refuses(
            "changed-turn",
            lambda: export_traces(
                root, "tamper-06", backup_destination=destination, scratch=scratch
            ),
        )
        turns_path.write_text(original_turns, encoding="utf-8")
        # A receipt swapped from another run refuses.
        swapped = json.loads(
            (tampered.receipts_path / "evaluation.json").read_text(encoding="utf-8")
        )
        swapped["run_id"] = "rehearsal-01"
        (tampered.receipts_path / "evaluation.json").write_text(
            json.dumps(swapped), encoding="utf-8"
        )
        refuses(
            "swapped-receipt",
            lambda: export_traces(
                root, "tamper-06", backup_destination=destination, scratch=scratch
            ),
        )
        restore_env(AUTHORIZATION_ENVS["trace-export"], None)
        # Missing labels block conclusions.
        restore_env(AUTHORIZATION_ENVS["label-import"], "1")
        refuses(
            "missing-labels",
            lambda: import_labels(
                root,
                "rehearsal-01",
                {"reviewer": "owner", "labels": []},
                backup_destination=destination,
                scratch=scratch,
            ),
        )
        restore_env(AUTHORIZATION_ENVS["label-import"], saved_stage_envs["label-import"])
        # No unchecked output: private material refuses in summaries.
        refuses("unchecked-output", lambda: run.write_summary("bad", {"claim": "private text"}))
        # Interruption: a reserved-but-incomplete stage never replays.
        interrupted = ResearchRun.create(
            root, "interrupted-04", synthetic_manifest("interrupted-04", calibration, test)
        )
        interrupted.reserve_stage("freeze")
        refuses("interrupted-run-blocked", lambda: interrupted.reserve_stage("freeze"))
        refuses(
            "interrupted-no-replay",
            lambda: ResearchRun.create(
                root, "interrupted-04", synthetic_manifest("interrupted-04", calibration, test)
            ),
        )
    finally:
        for name, variable in AUTHORIZATION_ENVS.items():
            restore_env(variable, saved_stage_envs[name])
    return failures


__all__ = [
    "AUTHORIZATION_ENVS",
    "calibrate",
    "evaluate",
    "export_traces",
    "freeze",
    "import_labels",
    "preflight",
    "research_manifest",
    "run_rehearsal",
    "synthetic_manifest",
    "validate_session_isolation",
]
