"""The conversational turn runtime: retrieve, draft, verify, answer.

Milestone 4 and 5 wiring. One turn:

1. validates the question and session, resolving pronouns only from that
   session (or asking for clarification);
2. retrieves up to five passages afresh with BM25 and maps them to stable
   per-turn handles, refusing unknown or stale handles;
3. drafts at most five atomic claims locally and deterministically, with
   strict schema validation and no free-form fallback;
4. rechecks each claim independently against its cited passage with the
   adopted evidence aggregation policy (windows, contradiction veto,
   calibrated threshold) and the Phase 05 verifier;
5. emits one atomic terminal event with only approved claims, numbered
   citations and withheld counts, or a safe abstention, clarification or
   error.

The mode is disabled unless an owner-authorized adoption record says the
aggregation policy passed the frozen gate. Failures never expose unchecked
draft text.
"""

from __future__ import annotations

import asyncio
import math
import os
import uuid
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.conversation import CONVERSATION_POLICY_VERSION, ConversationError
from app.conversation.aggregation import (
    SelectionPolicy,
    aggregate,
    passage_windows,
    select_candidates,
)
from app.conversation.generation import (
    ClaimGenerator,
    Draft,
    DraftClaim,
    EvidenceContext,
    validate_draft,
)
from app.conversation.sessions import Session, SessionStore, TurnRecord
from app.conversation.transport import (
    TurnRequest,
    abstain_result,
    answered_result,
    clarification_result,
    error_event,
    progress_event,
    result_event,
    started_event,
)
from app.neural_ranking.settings import file_sha256, read_json
from app.retrieval.ranking import RetrievalIndex, search
from app.verification import SUPPORTED, VerificationError
from app.verification.pairs import Pair
from app.verification.policy import Scored

ENABLED_ENV = "VIGILANTE_CONVERSATION_ENABLED"
ADOPTION_ENV = "VIGILANTE_CONVERSATION_ADOPTION"
MODEL_ENV = "VIGILANTE_CONVERSATION_MODEL"
VERIFIER_ADOPTION_ENV = "VIGILANTE_VERIFIER_ADOPTION"

MAX_PASSAGES = 5
DEFAULT_DEADLINE_SECONDS = 30.0
E_CONVERSATION_UNAVAILABLE = "E_CONVERSATION_UNAVAILABLE"
E_CONVERSATION_REQUEST = "E_CONVERSATION_REQUEST"
E_CONVERSATION_SESSION = "E_CONVERSATION_SESSION"
E_RETRIEVAL_FAILED = "E_RETRIEVAL_FAILED"
E_GENERATION_FAILED = "E_GENERATION_FAILED"
E_VERIFICATION_FAILED = "E_VERIFICATION_FAILED"


class ConversationUnavailable(Exception):
    """No adopted policy can serve conversation turns in this process."""


@dataclass(frozen=True)
class AdoptedConversationPolicy:
    """The frozen selection and aggregation policy adopted for live use."""

    selection: SelectionPolicy
    threshold: float | None
    policy_version: str = CONVERSATION_POLICY_VERSION
    required_verifier: dict[str, Any] | None = None


def _gate_criteria() -> dict[str, Any]:
    """The frozen gate targets the serving check recomputes independently."""
    from app.conversation.longcontext import SETTINGS_PATH

    criteria: dict[str, Any] = read_json(SETTINGS_PATH)["gate"]
    return criteria


def _suite_totals() -> tuple[int, int]:
    """The frozen test suite totals: (inputs, gold supported)."""
    from app.conversation.longcontext import load_cases

    cases = list(load_cases("test"))
    return len(cases), sum(case.label == SUPPORTED for case in cases)


def _mandatory_total() -> int:
    """The mandatory control count the frozen test suite actually contains."""
    from app.conversation.longcontext import load_cases

    return sum(case.mandatory for case in load_cases("test"))


_GATE_COUNT_KEYS = (
    "inputs",
    "gold_supported",
    "approvals",
    "true_approvals",
    "false_approvals",
    "non_supported",
    "unavailable",
)


def _is_count(value: Any) -> bool:
    """A gate count is an integer; booleans are not counts."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_count_record(name: str, counts: dict[str, Any]) -> None:
    """Corrections r03, finding 1: structural validation of one count record.

    Rejects malformed containers, missing or non-integer (including boolean)
    counts, negatives, impossible totals, contradictory arithmetic and
    disagreement with the frozen suite totals. Applied to every arm,
    including the full-passage baseline.
    """
    if not isinstance(counts, dict) or not all(
        _is_count(counts.get(key)) for key in _GATE_COUNT_KEYS
    ):
        raise ConversationError(f"the adopted {name} counts are malformed or incomplete")
    if any(counts[key] < 0 for key in _GATE_COUNT_KEYS):
        raise ConversationError(f"the adopted {name} counts contain impossible negatives")
    inputs_total, gold_total = _suite_totals()
    if counts["inputs"] != inputs_total or counts["gold_supported"] != gold_total:
        raise ConversationError(f"the adopted {name} counts disagree with the frozen suite totals")
    if counts["false_approvals"] != counts["approvals"] - counts["true_approvals"]:
        raise ConversationError(f"the adopted {name} counts are contradictory")
    if counts["non_supported"] != counts["inputs"] - counts["gold_supported"]:
        raise ConversationError(f"the adopted {name} counts are contradictory")
    if (
        counts["approvals"] > counts["inputs"]
        or counts["true_approvals"] > counts["gold_supported"]
    ):
        raise ConversationError(f"the adopted {name} counts contain impossible totals")
    if (
        counts["false_approvals"] > counts["non_supported"]
        or counts["unavailable"] > counts["inputs"]
    ):
        raise ConversationError(f"the adopted {name} counts contain impossible totals")


def _validate_gate_counts(counts: dict[str, Any]) -> None:
    """Deployment minima, applied to the deployable window arm only."""
    criteria = _gate_criteria()
    precision = counts["true_approvals"] / counts["approvals"] if counts["approvals"] else 0.0
    if precision < float(criteria["min_support_precision"]):
        raise ConversationError("the adopted gate counts are below the support precision target")
    false_rate = (
        counts["false_approvals"] / counts["non_supported"] if counts["non_supported"] else 0.0
    )
    if false_rate > float(criteria["max_false_approval_rate"]):
        raise ConversationError("the adopted gate counts are above the false approval target")
    if counts["approvals"] < int(criteria["min_approvals"]):
        raise ConversationError("the adopted gate counts are below the minimum approvals")


def _comparator_threshold_grid() -> list[float]:
    """The calibration threshold grid the producer searches, recomputed from
    the frozen settings with the producer's own formula."""
    from app.conversation.longcontext import SETTINGS_PATH

    grid: dict[str, Any] = read_json(SETTINGS_PATH)["threshold_grid"]
    low = float(grid["low"])
    high = float(grid["high"])
    steps = int(grid["steps"])
    return [low + (high - low) * step / (steps - 1) for step in range(steps)]


def _validate_comparators(comparators: Any) -> None:
    """Corrections r04, finding 1: comparator equality is not eligibility.

    The producer always records both baseline arms; a measured arm carries
    ``available`` exactly True with a threshold from the frozen calibration
    grid, and an unmeasured arm carries no threshold. Serving requires a
    measured full-passage baseline, or the recall gain is unproven and the
    record cannot be adopted.
    """
    from app.conversation.experiment import BASELINES

    if not isinstance(comparators, dict) or set(comparators) != set(BASELINES):
        raise ConversationError("the frozen comparator settings are missing or malformed")
    for name, comparator in comparators.items():
        if not isinstance(comparator, dict):
            raise ConversationError("the frozen comparator settings are missing or malformed")
        threshold = comparator.get("threshold")
        if comparator.get("available") is True:
            if not (
                isinstance(threshold, float)
                and math.isfinite(threshold)
                and threshold in _comparator_threshold_grid()
            ):
                raise ConversationError(
                    f"the frozen {name} comparator threshold was never producible by calibration"
                )
        elif threshold is not None:
            raise ConversationError(
                f"the frozen {name} comparator claims no measurement but a threshold"
            )
    if comparators["full_passage"].get("available") is not True:
        raise ConversationError("the full-passage baseline was never measured")


def _manifest_checkpoint_identity() -> str | None:
    """Corrections r03, finding 2: the frozen checkpoint identity recomputed
    from the approved local checkpoint, never from a report-supplied path."""
    adoption = os.environ.get(VERIFIER_ADOPTION_ENV)
    if not adoption:
        return None
    try:
        from app.conversation.longcontext import frozen_inputs
        from app.verification.adoption import validate_adoption

        checkpoint = validate_adoption(Path(adoption)).checkpoint
        return str(frozen_inputs(checkpoint)["checkpoint_sha256"])
    except Exception:
        return None


def load_conversation_adoption(path: Path) -> AdoptedConversationPolicy:
    """Load the adoption record only when the full serving evidence matches.

    Corrections r01 finding 3, r02 finding 1, r03 and r04: serving requires the
    adoption record, the frozen run manifest, both single-use locks, the
    passing test report and the calibration report to agree — one finite
    non-null threshold reconciled across the adoption record, the nested
    policy, the report and the manifest; selection settings within their
    configured bounds; complete count records for both arms (as mappings,
    refusing wrong shapes without escaping) validated
    against the frozen suite totals with recalls derived from the counts
    (reported values must agree) and a strict gain over the measured
    baseline; the complete mandatory set; the chosen policy matching the
    calibration report; comparator settings that match the calibration and
    record a measured full-passage baseline with a threshold the frozen
    calibration grid could produce; the calibration verifier
    identity matching the test report and the approved runtime; the frozen
    checkpoint identity and label fingerprints recomputed from the approved
    local checkpoint and the frozen suites; and the verifier identity and
    temperature the frozen run used. Anything missing, stale, malformed or
    contradictory fails closed.
    """
    record = read_json(path)
    if record.get("adopted") is not True or record.get("policy_version") != (
        CONVERSATION_POLICY_VERSION
    ):
        raise ConversationError("the conversation policy is not adopted under the current version")
    threshold = record.get("threshold")
    if not (isinstance(threshold, float) and math.isfinite(threshold) and 0.5 <= threshold <= 0.99):
        raise ConversationError("the adopted threshold is missing or invalid")
    raw = record.get("policy")
    if not isinstance(raw, dict):
        raise ConversationError("the adopted policy record is malformed")
    # One threshold everywhere: the outer value must equal the frozen nested one.
    if raw.get("threshold") != threshold:
        raise ConversationError("the adopted threshold differs from the frozen policy threshold")
    try:
        selection = SelectionPolicy(
            max_window_sentences=int(raw["max_window_sentences"]),
            max_window_code_points=int(raw["max_window_code_points"]),
            max_candidates=int(raw["max_candidates"]),
        )
    except (KeyError, TypeError, ValueError, VerificationError):
        raise ConversationError("the adopted selection settings are out of bounds") from None
    expected = record.get("report_sha256")
    if not isinstance(expected, str) or not expected:
        raise ConversationError("the adoption record lacks the test report hash")
    report = path.parent / "reports" / "evaluation-test.json"
    if not report.is_file():
        raise ConversationError("the adopted test report is missing")
    if file_sha256(report) != expected:
        raise ConversationError("the adopted report changed after the freeze")
    outcome = read_json(report)
    if outcome.get("adopted") is not True:
        raise ConversationError("the adopted test report does not record a passing gate")
    if outcome.get("reasons"):
        raise ConversationError("the adopted test report records gate failures")
    if outcome.get("policy_version") != CONVERSATION_POLICY_VERSION:
        raise ConversationError("the adopted test report uses a different policy version")
    if outcome.get("policy") != raw:
        raise ConversationError("the adopted selection settings differ from the frozen run")
    # Corrections r04, finding 2: the counts container must be a mapping
    # before either arm is accessed; a wrong shape is a controlled refusal
    # rather than an uncaught AttributeError.
    counts_container = outcome.get("counts")
    if not isinstance(counts_container, dict):
        raise ConversationError("the adopted test report lacks gate counts")
    counts = counts_container.get("window_policy")
    if not isinstance(counts, dict):
        raise ConversationError("the adopted test report lacks gate counts")
    _validate_count_record("window policy", counts)
    _validate_gate_counts(counts)
    full_counts = counts_container.get("full_passage")
    if not isinstance(full_counts, dict):
        raise ConversationError("the full-passage baseline evidence is missing or unmeasured")
    _validate_count_record("full-passage baseline", full_counts)
    # Derive both recalls from the counts; reported values must agree.
    from app.conversation.aggregation import supported_recall

    window_recall = supported_recall(counts)
    full_recall = supported_recall(full_counts)
    if window_recall is None or full_recall is None:
        raise ConversationError("the supported recall evidence has a zero denominator")
    reported = outcome.get("supported_recall")
    if not isinstance(reported, dict):
        raise ConversationError("the adopted test report lacks supported recall evidence")
    if (
        reported.get("window_policy") != window_recall
        or reported.get("full_passage") != full_recall
    ):
        raise ConversationError("the reported supported recall disagrees with the counts")
    gain = float(_gate_criteria().get("min_supported_recall_gain_over_full_passage", 0.0))
    if window_recall <= full_recall + gain:
        raise ConversationError(
            "the adopted supported recall is not above the measured full-passage baseline"
        )
    mandatory = outcome.get("mandatory")
    if not isinstance(mandatory, dict):
        raise ConversationError("the adopted test report lacks mandatory control evidence")
    approved = mandatory.get("approved")
    if not isinstance(approved, list) or approved:
        raise ConversationError("the adopted test report records approved mandatory controls")
    total = mandatory.get("total")
    if not _is_count(total) or total != _mandatory_total():
        raise ConversationError("the adopted mandatory control set is incomplete")
    verifier = outcome.get("verifier")
    if (
        not isinstance(verifier, dict)
        or not isinstance(verifier.get("checkpoint_revision"), str)
        or not isinstance(verifier.get("model_version"), str)
    ):
        raise ConversationError("the adopted test report lacks the verifier identity")
    verifier_temperature = verifier.get("temperature")
    if not (
        isinstance(verifier_temperature, float)
        and math.isfinite(verifier_temperature)
        and verifier_temperature > 0
    ):
        raise ConversationError("the adopted verifier temperature is invalid")
    manifest_path = path.parent / "run-manifest.json"
    if not manifest_path.is_file():
        raise ConversationError("the frozen run manifest is missing")
    manifest = read_json(manifest_path)
    if manifest.get("policy_version") != CONVERSATION_POLICY_VERSION:
        raise ConversationError("the frozen run manifest uses a different policy version")
    if manifest.get("policy") != raw:
        raise ConversationError("the adoption record names a different frozen policy")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ConversationError("the frozen run manifest lacks input identities")
    from app.conversation.longcontext import LONGCONTEXT_DIR, SETTINGS_PATH

    for key, frozen_path in (
        ("settings_sha256", SETTINGS_PATH),
        ("calibration_sha256", LONGCONTEXT_DIR / "calibration.json"),
        ("test_sha256", LONGCONTEXT_DIR / "test.json"),
    ):
        if inputs.get(key) != file_sha256(frozen_path):
            raise ConversationError("the frozen inputs changed after the run")
    calibration_path = path.parent / "calibration-report.json"
    expected_calibration = manifest.get("calibration_report_sha256")
    if not isinstance(expected_calibration, str) or not expected_calibration:
        raise ConversationError("the frozen run manifest lacks the calibration hash")
    if not calibration_path.is_file() or file_sha256(calibration_path) != expected_calibration:
        raise ConversationError("the frozen calibration evidence is missing or changed")
    # Corrections r03, finding 2: the calibration contents must match the run.
    calibration = read_json(calibration_path)
    chosen = calibration.get("chosen")
    if not isinstance(chosen, dict) or chosen.get("policy") != raw:
        raise ConversationError("the frozen calibration chose a different policy")
    comparators = manifest.get("comparators")
    if calibration.get("comparators") != comparators:
        raise ConversationError("the frozen comparator settings disagree with the calibration")
    # Corrections r04, finding 1: equality is not eligibility — the frozen
    # comparator mapping must record a measured full-passage baseline.
    _validate_comparators(comparators)
    calibration_verifier = calibration.get("verifier")
    if not isinstance(calibration_verifier, dict):
        raise ConversationError("the frozen calibration lacks the verifier identity")
    for key in ("checkpoint_revision", "model_version", "temperature"):
        if calibration_verifier.get(key) != verifier.get(key):
            raise ConversationError("the calibration and test runs used different verifiers")
    # The frozen checkpoint identity is recomputed from the approved local
    # checkpoint, never taken from a report-supplied path.
    actual_checkpoint = _manifest_checkpoint_identity()
    if actual_checkpoint is None or actual_checkpoint != inputs.get("checkpoint_sha256"):
        raise ConversationError(
            "the frozen checkpoint identity does not match the approved verifier"
        )
    # Remaining frozen fingerprints: the label assignments of both suites.
    from app.conversation.longcontext import label_fingerprint, load_cases

    for split in ("calibration", "test"):
        expected_labels = label_fingerprint(list(load_cases(split)))["labels_sha256"]
        if inputs.get(f"{split}_labels_sha256") != expected_labels:
            raise ConversationError(f"the frozen {split} label assignments changed after the run")
    digest = file_sha256(manifest_path)
    for name in ("heldout.lock", "scored.lock"):
        lock = path.parent / name
        if not lock.is_file():
            raise ConversationError(f"the {name} evidence is missing")
        if lock.read_text(encoding="utf-8").strip() != digest:
            raise ConversationError(f"the {name} evidence is stale")
    return AdoptedConversationPolicy(
        selection,
        threshold,
        required_verifier={
            "checkpoint_revision": verifier["checkpoint_revision"],
            "model_version": verifier["model_version"],
            "temperature": verifier_temperature,
        },
    )


class VerifierPort:
    """Async scoring port over any batched scorer with a deadline."""

    def __init__(self, score_callable: Any) -> None:
        self._score = score_callable

    async def score(self, pairs: Sequence[Pair], timeout: float) -> list[Scored]:
        return await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(None, self._score, list(pairs)),
            timeout=max(timeout, 0.0),
        )


@dataclass(frozen=True)
class VerifiedClaim:
    """One draft claim with its aggregation outcome."""

    claim: DraftClaim
    decision: str
    reason: str
    score: float | None
    passage_id: str
    citation_index: int | None


class ConversationRuntime:
    """One configured conversational engine instance."""

    def __init__(
        self,
        *,
        generator: ClaimGenerator,
        verifier: Any,
        policy: AdoptedConversationPolicy,
        deadline_seconds: float = DEFAULT_DEADLINE_SECONDS,
        store: SessionStore | None = None,
        generation_executor: ThreadPoolExecutor | None = None,
        verifier_temperature: float = 1.0,
    ) -> None:
        self._generator = generator
        self._verifier = verifier
        self._policy = policy
        self._verifier_temperature = float(verifier_temperature)
        self._deadline = float(deadline_seconds)
        self._store = store if store is not None else SessionStore()
        self._executor = generation_executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="conversation"
        )

    @property
    def store(self) -> SessionStore:
        return self._store

    @property
    def policy(self) -> AdoptedConversationPolicy:
        return self._policy

    def model_identity(self) -> dict[str, Any]:
        return {
            "generator_version": self._generator.version,
            "policy_version": self._policy.policy_version,
            "threshold": self._policy.threshold,
            "selection": self._policy.selection.to_record(),
        }

    async def run_turn(
        self, index: RetrievalIndex, corpus: dict[str, Any], request: TurnRequest
    ) -> AsyncIterator[dict[str, Any]]:
        """Run one turn and yield NDJSON events in order."""
        request_id = uuid.uuid4().hex
        try:
            session = self._enter_session(request)
        except ConversationError as error:
            yield error_event(
                request_id=request_id,
                session_id=request.session_id or "",
                turn_id="",
                seq=1,
                code=E_CONVERSATION_SESSION,
                message=str(error),
            )
            return
        turn_id = uuid.uuid4().hex
        seq = 0

        def advance() -> int:
            nonlocal seq
            seq += 1
            return seq

        yield started_event(
            request_id=request_id,
            session_id=session.session_id,
            turn_id=turn_id,
            corpus=corpus,
            model=self.model_identity(),
        )
        began = asyncio.get_running_loop().time()

        def remaining() -> float:
            return self._deadline - (asyncio.get_running_loop().time() - began)

        try:
            resolved, needs_clarification = self._store.resolve_question(session, request.question)
            if needs_clarification:
                self._store.record_turn(
                    session,
                    TurnRecord(turn_id, request.question, resolved, "clarification", None),
                )
                yield result_event(
                    request_id=request_id,
                    session_id=session.session_id,
                    turn_id=turn_id,
                    seq=advance(),
                    result=clarification_result("Could you name the thing you are asking about?"),
                )
                return

            yield progress_event(
                request_id=request_id,
                session_id=session.session_id,
                turn_id=turn_id,
                seq=advance(),
                stage="retrieving",
                detail={"max_passages": MAX_PASSAGES},
            )
            try:
                hits = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(
                        None, lambda: search(index, resolved, MAX_PASSAGES)
                    ),
                    remaining(),
                )
            except Exception:
                yield error_event(
                    request_id=request_id,
                    session_id=session.session_id,
                    turn_id=turn_id,
                    seq=advance(),
                    code=E_RETRIEVAL_FAILED,
                    message="The answer could not be produced.",
                )
                return
            if not hits:
                self._store.record_turn(
                    session, TurnRecord(turn_id, request.question, resolved, "abstained", None)
                )
                yield result_event(
                    request_id=request_id,
                    session_id=session.session_id,
                    turn_id=turn_id,
                    seq=advance(),
                    result=abstain_result("no_lexical_evidence", 0, {}),
                )
                return

            handles = {f"h{position + 1}": hit.passage_id for position, hit in enumerate(hits)}
            evidence = [
                EvidenceContext(
                    handle=f"h{position + 1}",
                    title=index.sources[hit.source_id]["title"],
                    source_url=hit.source_url,
                    text=hit.text,
                )
                for position, hit in enumerate(hits)
            ]

            yield progress_event(
                request_id=request_id,
                session_id=session.session_id,
                turn_id=turn_id,
                seq=advance(),
                stage="drafting",
                detail={"evidence_count": len(evidence)},
            )
            try:
                payload = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(
                        self._executor,
                        lambda: self._generator.generate(request.question, evidence),
                    ),
                    remaining(),
                )
                draft = validate_draft(
                    {
                        "claims": [
                            {"claim_id": c.claim_id, "text": c.text, "handle": c.handle}
                            for c in payload.claims
                        ]
                    },
                    evidence,
                    payload.model_version,
                )
            except Exception:
                yield error_event(
                    request_id=request_id,
                    session_id=session.session_id,
                    turn_id=turn_id,
                    seq=advance(),
                    code=E_GENERATION_FAILED,
                    message="The draft could not be produced or did not validate.",
                )
                return

            yield progress_event(
                request_id=request_id,
                session_id=session.session_id,
                turn_id=turn_id,
                seq=advance(),
                stage="verifying",
                detail={"draft_claim_count": len(draft.claims)},
            )
            verified = await self._verify_claims(index, draft, evidence, handles, remaining())

            approved = [item for item in verified if item.decision == "approved"]
            withheld: dict[str, int] = {}
            for item in verified:
                if item.decision != "approved":
                    withheld[item.reason] = withheld.get(item.reason, 0) + 1
            citations: list[dict[str, Any]] = []
            claim_records: list[dict[str, Any]] = []
            if approved:
                for item in approved:
                    hit = next(h for h in hits if h.passage_id == item.passage_id)
                    number = len(citations) + 1
                    citations.append(
                        {
                            "number": number,
                            "passage_id": item.passage_id,
                            "title": index.sources[hit.source_id]["title"],
                            "source_url": hit.source_url,
                            "start": hit.start,
                            "end": hit.end,
                            "score": hit.score,
                        }
                    )
                    claim_records.append(
                        {
                            "claim_id": item.claim.claim_id,
                            "text": item.claim.text,
                            "citation": number,
                            "score": item.score,
                        }
                    )
            status = "answered" if claim_records else "abstained"
            self._store.record_turn(
                session,
                TurnRecord(turn_id, request.question, resolved, status, None),
            )
            if claim_records:
                result = answered_result(claim_records, citations, withheld)
            else:
                result = abstain_result("no_supported_claims", len(draft.claims), withheld)
            yield result_event(
                request_id=request_id,
                session_id=session.session_id,
                turn_id=turn_id,
                seq=advance(),
                result=result,
            )
        except TimeoutError:
            yield error_event(
                request_id=request_id,
                session_id=session.session_id,
                turn_id=turn_id,
                seq=advance(),
                code=E_CONVERSATION_UNAVAILABLE,
                message="The turn exceeded its deadline; nothing was kept.",
            )
        except Exception:
            yield error_event(
                request_id=request_id,
                session_id=session.session_id,
                turn_id=turn_id,
                seq=advance(),
                code=E_VERIFICATION_FAILED,
                message="The turn could not be completed; nothing was kept.",
            )

    def _enter_session(self, request: TurnRequest) -> Session:
        if request.reset:
            if request.session_id is None:
                raise ConversationError("reset needs a session")
            return self._store.create()
        if request.session_id is None:
            return self._store.create()
        return self._store.get(request.session_id)

    async def _verify_claims(
        self,
        index: RetrievalIndex,
        draft: Draft,
        evidence: Sequence[EvidenceContext],
        handles: dict[str, str],
        timeout: float,
    ) -> list[VerifiedClaim]:
        """Recheck each claim independently against its cited passage."""
        composite = draft.composite_claims()
        results: list[VerifiedClaim] = []
        pending: list[tuple[DraftClaim, list[Any], str]] = []
        for claim in draft.claims:
            if claim in composite:
                results.append(
                    VerifiedClaim(
                        claim, "withheld", "composite_claim", None, handles[claim.handle], None
                    )
                )
                continue
            passage_id = handles[claim.handle]
            passage = index.passages[passage_id]
            windows = select_candidates(
                claim.text,
                passage_windows(passage["text"], self._policy.selection),
                self._policy.selection,
            )
            pending.append((claim, windows, passage_id))
        if pending:
            pairs: list[Pair] = []
            spans: list[tuple[int, int]] = []
            for claim_index, (claim, windows, _passage) in enumerate(pending):
                for window_index, window in enumerate(windows):
                    pairs.append(Pair(claim.claim_id, window.text, claim.text))
                    spans.append((claim_index, window_index))
            scored = await self._verifier_scored(pairs, timeout)
            grouped: list[list[Scored]] = [[] for _ in pending]
            for (claim_index, _window_index), item in zip(spans, scored, strict=True):
                grouped[claim_index].append(item)
            temperature = self._verifier_temperature
            for (claim, _windows, passage_id), claim_scores in zip(pending, grouped, strict=True):
                decision = aggregate(claim_scores, temperature, self._policy.threshold)
                results.append(
                    VerifiedClaim(
                        claim, decision.decision, decision.reason, decision.score, passage_id, None
                    )
                )
        return results

    async def _verifier_scored(self, pairs: Sequence[Pair], timeout: float) -> list[Scored]:
        """Call the sync batch scorer (``score(pairs)``) off the event loop."""
        score = getattr(self._verifier, "score", None)
        if score is None:
            raise ConversationError("the verifier has no scoring interface")
        try:
            return await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(None, score, list(pairs)),
                timeout=max(timeout, 0.0),
            )
        except TimeoutError:
            raise
        except Exception as error:
            raise ConversationError(f"verification failed: {error}") from None


def local_generator_from_env() -> ClaimGenerator | None:
    """Load the local instruction model when explicitly configured."""
    model_path = os.environ.get(MODEL_ENV)
    if not model_path:
        return None
    from app.conversation.local_model import LocalGenerator

    return LocalGenerator(Path(model_path))


def conversation_runtime_from_env() -> ConversationRuntime | None:
    """Build the conversation runtime only when fully and explicitly enabled.

    Corrections r01, finding 3: the runtime resolves the single Phase 05
    approved verifier once and reuses that instance; its identity and adopted
    temperature must match the frozen conversation run, with no silent 1.0
    fallback. Anything missing, stale or mismatched fails closed and the
    conversation mode reports itself as unavailable.
    """
    if os.environ.get(ENABLED_ENV) != "1":
        return None
    adoption = os.environ.get(ADOPTION_ENV)
    if not adoption:
        return None
    generator = local_generator_from_env()
    if generator is None:
        return None
    try:
        policy = load_conversation_adoption(Path(adoption))
    except ConversationError:
        return None
    approved = _approved_verifier()
    if approved is None:
        return None
    if policy.required_verifier is not None and not _verifier_matches(
        policy.required_verifier, approved
    ):
        return None
    return ConversationRuntime(
        generator=generator,
        verifier=approved.model,
        policy=policy,
        verifier_temperature=float(approved.temperature),
    )


def _approved_verifier() -> Any | None:
    """The one Phase 05 approved verifier instance, or None (fail closed)."""
    from app.verification.service import VerifierRuntime

    return VerifierRuntime.from_env().approved


def _verifier_matches(required: dict[str, Any], approved: Any) -> bool:
    """The loaded verifier must be the one the frozen run evaluated."""
    if getattr(approved.model, "version", None) != required.get("model_version"):
        return False
    try:
        if float(approved.temperature) != float(required["temperature"]):
            return False
    except (TypeError, ValueError):
        return False
    revision = _verifier_checkpoint_revision()
    return revision is not None and revision == required.get("checkpoint_revision")


def _verifier_checkpoint_revision() -> str | None:
    """Directory revision of the Phase 05 adopted checkpoint, if configured."""
    path = os.environ.get(VERIFIER_ADOPTION_ENV)
    if not path:
        return None
    try:
        from app.neural_ranking.torch_backend import directory_revision
        from app.verification.adoption import validate_adoption

        return directory_revision(validate_adoption(Path(path)).checkpoint)
    except Exception:
        return None


__all__ = [
    "AdoptedConversationPolicy",
    "ConversationRuntime",
    "ConversationUnavailable",
    "VerifierPort",
    "conversation_runtime_from_env",
    "load_conversation_adoption",
    "local_generator_from_env",
]
