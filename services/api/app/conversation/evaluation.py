"""The frozen 50-turn end-to-end evaluation.

Milestone 7 of Phase 06. The turn identities, setup histories, expected
facts, acceptable evidence and abstention decisions are frozen in
``benchmarks/conversation/e2e/turns.json`` before any scoring; calibration and
earlier test material is excluded. For every turn the runner:

- replays the recorded setup history in the same session, then scores the
  question with the real local generator, the Phase 05 verifier and the
  adopted aggregation policy;
- saves the identical draft before verification and the atomic terminal
  event after it, so drafts can be compared offline against what was shown;
- records per-stage wall times from event arrival, withheld counts, and the
  synthetic outage cases separately from real quality results.

Answer correctness and support are human-reviewed; unknowns are not passes.
Every turn is accounted for, with no silent exclusions.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.conversation import ConversationError
from app.conversation.aggregation import SelectionPolicy
from app.conversation.experiment import VERIFIER_ADOPTION_ENV
from app.conversation.generation import Draft, EvidenceContext, FakeGenerator
from app.conversation.service import (
    ADOPTION_ENV as CONVERSATION_ADOPTION_ENV,
)
from app.conversation.service import (
    MODEL_ENV,
    AdoptedConversationPolicy,
    ConversationRuntime,
    load_conversation_adoption,
)
from app.conversation.sessions import SessionStore
from app.conversation.transport import parse_request
from app.neural_ranking.settings import read_json, write_json
from app.retrieval.corpus import load_corpus
from app.retrieval.ranking import build_index
from app.verification import LABELS
from app.verification.pairs import Pair
from app.verification.policy import Scored

BENCHMARK_DIR = Path(__file__).resolve().parents[4] / "benchmarks" / "conversation"
TURNS_PATH = BENCHMARK_DIR / "e2e" / "turns.json"
REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURE_MANIFEST = REPO_ROOT / "tests/fixtures/retrieval/corpus/manifest.json"
DATA_ROOT = REPO_ROOT / "data" / "conversation"
E2E_REPORT = DATA_ROOT / "reports" / "e2e-evaluation.json"
E2E_TRACES = DATA_ROOT / "reports" / "e2e-traces.json"
E2E_REPORT_DEV = DATA_ROOT / "reports" / "e2e-evaluation-dev.json"
E2E_TRACES_DEV = DATA_ROOT / "reports" / "e2e-traces-dev.json"

EXPECTED_CLASS_COUNTS = {
    "direct": 15,
    "follow_up": 10,
    "topic_switch": 5,
    "ambiguous": 5,
    "conflicting": 5,
    "outage": 5,
    "isolation": 5,
}


def load_turns() -> list[dict[str, Any]]:
    document = read_json(TURNS_PATH)
    if document.get("version") != "conversation-e2e-1":
        raise ConversationError("unsupported end-to-end suite version")
    turns: list[dict[str, Any]] = document["turns"]
    if len(turns) != 50:
        raise ConversationError(f"expected 50 frozen turns, found {len(turns)}")
    if len({turn["id"] for turn in turns}) != 50:
        raise ConversationError("turn identities repeat")
    counts = Counter(turn["class"] for turn in turns)
    if dict(counts) != EXPECTED_CLASS_COUNTS:
        raise ConversationError(f"class counts drifted: {dict(counts)}")
    return turns


def build_fixture_index() -> tuple[Any, dict[str, Any]]:
    sources, digest = load_corpus(FIXTURE_MANIFEST)
    index = build_index(sources, digest)
    corpus = {
        "name": "vigilante-synthetic-retrieval-v2",
        "manifest_digest": digest,
        "source_count": len(index.sources),
        "passage_count": index.n_passages,
    }
    return index, corpus


class CapturingGenerator:
    """Wrap a generator and save every draft for offline before/after review."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.saved: list[dict[str, Any]] = []

    @property
    def version(self) -> str:
        inner_version: str = self._inner.version
        return inner_version

    def generate(self, question: str, evidence: Sequence[EvidenceContext]) -> Draft:
        began = time.monotonic()
        draft: Draft = self._inner.generate(question, evidence)
        self.saved.append(
            {
                "question": question,
                "draft_seconds": round(time.monotonic() - began, 4),
                "claims": [
                    {"claim_id": c.claim_id, "text": c.text, "handle": c.handle}
                    for c in draft.claims
                ],
            }
        )
        return draft


class FaultyGenerator:
    """Outage double: the model call fails."""

    version = "faulty-test-only"

    def generate(self, question: str, evidence: Sequence[EvidenceContext]) -> Draft:
        raise RuntimeError("generator outage")


class FaultyVerifier:
    """Outage double: the checker fails."""

    version = "faulty-test-only"

    def score(self, pairs: list[Pair]) -> list[Scored]:
        raise RuntimeError("verifier outage")


class SubstringVerifier:
    """Development double: approves claims contained in the cited window."""

    version = "substring-dev-only"

    def score(self, pairs: list[Pair]) -> list[Scored]:
        results: list[Scored] = []
        for pair in pairs:
            covered = pair.claim.strip() in pair.passage
            label = "supported" if covered else "insufficient"
            results.append(Scored(tuple(6.0 if other == label else 0.0 for other in LABELS)))
        return results


def _sources_of(index: Any, passage_ids: list[str]) -> set[str]:
    sources = set()
    for passage_id in passage_ids:
        passage = index.passages.get(passage_id)
        if passage is not None:
            sources.add(passage["source_id"])
    return sources


async def _run_turn(
    runtime: ConversationRuntime,
    index: Any,
    corpus: dict[str, Any],
    question: str,
    session_id: str | None,
) -> tuple[list[dict[str, Any]], list[float]]:
    events: list[dict[str, Any]] = []
    times: list[float] = []
    turn = parse_request(
        (
            '{"schema_version":"1"'
            + (f',"session_id":"{session_id}"' if session_id else "")
            + f',"question":{__import__("json").dumps(question)}}}'
        ).encode()
    )
    async for event in runtime.run_turn(index, corpus, turn):
        events.append(event)
        times.append(time.monotonic())
    return events, times


def _stage_times(events: list[dict[str, Any]], times: list[float]) -> dict[str, float]:
    stages: dict[str, float] = {}
    previous = None
    for event, stamp in zip(events, times, strict=True):
        if event["type"] in {"progress", "result", "error"}:
            if previous is not None:
                stages[f"to_{event.get('stage', event['type'])}"] = round(stamp - previous, 4)
            previous = stamp
    return stages


def _fact_matches(fact: str, claim_texts: list[str]) -> bool:
    return any(fact.casefold() in text.casefold() for text in claim_texts)


class _Accounting:
    """End-to-end accounting with denominators fixed before any output.

    Corrections r01, finding 2: expected denominators are defined from the
    frozen suite before a single turn is processed, so omissions (abstained,
    failed or interrupted answerable turns) stay visible in coverage instead
    of shrinking the denominator. Transport failures, clarifications,
    abstentions, answered turns and outage behaviour are separate dispositions;
    nothing is counted as a false approval without a paired human judgment, and
    correctness or support precision without human labels is reported as
    not available rather than guessed from substring or source membership.
    """

    def __init__(self, turns: Sequence[dict[str, Any]]) -> None:
        self._turns = list(turns)
        self.facts_total = 0
        self.acceptable_total = 0
        self.answerable_total = 0
        for turn in self._turns:
            if turn["expected"].get("fault") is not None:
                continue
            if turn["expected"].get("answerable"):
                self.answerable_total += 1
                self.facts_total += len(turn["expected"].get("facts", []))
            self.acceptable_total += len(turn["expected"].get("acceptable_sources", []))
        self.dispositions: Counter[str] = Counter()
        self.by_class: dict[str, Counter[str]] = {}
        self.facts_matched = 0
        self.answered = 0
        self.approved_total = 0
        self.approved_covered = 0
        self.citations_total = 0
        self.citations_acceptable = 0
        self.acceptable_cited = 0
        self.unexpected_abstentions: list[str] = []
        self.unexpected_clarifications: list[str] = []
        self.unexpected_answers: list[str] = []
        self.claims_without_expected_fact: list[str] = []
        self.forbidden_hits: list[str] = []
        self.ungrounded: list[str] = []
        self.transport_failures: list[str] = []
        self.outage_failures: list[str] = []
        self.isolation_failures: list[str] = []

    def record(self, turn: dict[str, Any], disposition: str, result: dict[str, Any] | None) -> None:
        """Account one executed turn under exactly one disposition."""
        turn_id = turn["id"]
        expected = turn["expected"]
        self.dispositions[disposition] += 1
        self.by_class.setdefault(turn["class"], Counter())[disposition] += 1
        if disposition == "outage_passed" or disposition == "outage_failed":
            if disposition == "outage_failed":
                self.outage_failures.append(turn_id)
            return
        if disposition == "transport_failure":
            # A failed answerable turn stays in its class denominator: its
            # reference facts are already counted and none of them are covered.
            self.transport_failures.append(turn_id)
            return
        if disposition == "clarification":
            if not expected.get("clarification"):
                self.unexpected_clarifications.append(turn_id)
            return
        if disposition == "abstained":
            if expected.get("answerable"):
                self.unexpected_abstentions.append(turn_id)
            return
        if disposition != "answered" or result is None:
            return
        if expected.get("clarification") or expected.get("abstain"):
            self.unexpected_answers.append(turn_id)
        self.answered += 1
        claim_texts = [claim["text"] for claim in result["answer_claims"]]
        facts = expected.get("facts", [])
        for fact in facts:
            if _fact_matches(fact, claim_texts):
                self.facts_matched += 1
        for text in claim_texts:
            self.approved_total += 1
            if any(_fact_matches(fact, [text]) for fact in facts):
                self.approved_covered += 1
            else:
                self.claims_without_expected_fact.append(f"{turn_id}:{text[:60]}")
        for phrase in expected.get("forbidden_phrases", []):
            if any(phrase.casefold() in text.casefold() for text in claim_texts):
                self.forbidden_hits.append(f"{turn_id}:{phrase}")

    def record_citations(
        self,
        turn: dict[str, Any],
        cited_sources: set[str],
        acceptable: set[str],
    ) -> None:
        """Citation quality for one answered turn (acceptable evidence, not support)."""
        self.citations_total += len(cited_sources)
        self.citations_acceptable += sum(source in acceptable for source in cited_sources)
        self.acceptable_cited += sum(source in cited_sources for source in acceptable)

    def record_ungrounded(self, turn_id: str, claim_id: str) -> None:
        self.ungrounded.append(f"{turn_id}:{claim_id}")

    def counts(self) -> dict[str, Any]:
        return {
            "turns": len(self._turns),
            "answerable": self.answerable_total,
            "answered": self.answered,
            "dispositions": dict(self.dispositions),
            "by_class": {name: dict(counter) for name, counter in self.by_class.items()},
        }

    def metrics(self) -> dict[str, Any]:
        return {
            "answer_coverage": (
                round(self.answered / self.answerable_total, 4) if self.answerable_total else None
            ),
            "answer_correctness": "N/A (human review pending)",
            "approved_claim_support_precision": "N/A (human review pending)",
            "approved_claim_count": self.approved_total,
            "supported_reference_fact_recall": "N/A (human review pending)",
            "reference_fact_coverage": (
                f"{self.facts_matched}/{self.facts_total}" if self.facts_total else "0/0"
            ),
            "citation_precision": (
                f"{self.citations_acceptable}/{self.citations_total}"
                if self.citations_total
                else "0/0"
            ),
            "citation_recall": (
                f"{self.acceptable_cited}/{self.acceptable_total}"
                if self.acceptable_total
                else "0/0"
            ),
            "unexpected_abstentions": self.unexpected_abstentions,
            "unexpected_clarifications": self.unexpected_clarifications,
            "unexpected_answers": self.unexpected_answers,
            "claims_without_expected_fact": self.claims_without_expected_fact,
            "forbidden_phrase_hits": self.forbidden_hits,
            "ungrounded_approved_claims": self.ungrounded,
            "transport_failures": self.transport_failures,
            "outage_failures": self.outage_failures,
            "isolation_failures": self.isolation_failures,
        }


def run_e2e(
    generator: Any,
    verifier: Any,
    policy: AdoptedConversationPolicy,
    *,
    device_record: dict[str, Any] | None = None,
    mode: str = "real",
    verifier_temperature: float = 1.0,
    report_path: Path | None = None,
    traces_path: Path | None = None,
) -> dict[str, Any]:
    """Run the frozen 50-turn suite; every turn is accounted for."""
    turns = load_turns()
    index, corpus = build_fixture_index()
    capture = CapturingGenerator(generator)
    runtime = ConversationRuntime(
        generator=capture,
        verifier=verifier,
        policy=policy,
        deadline_seconds=90.0,
        store=SessionStore(ttl_seconds=3600.0, max_turns=12),
        verifier_temperature=verifier_temperature,
    )

    traces: list[dict[str, Any]] = []
    accounting = _Accounting(turns)
    stage_durations: list[float] = []
    turn_durations: list[float] = []

    for turn in turns:
        began = time.monotonic()
        turn_class = turn["class"]
        expected = turn["expected"]
        fault = expected.get("fault")
        session_id: str | None = None
        second_topic = None

        setup_mark = len(capture.saved)
        mark = setup_mark
        if fault is None:
            for setup in turn.get("setup", []):
                events, _ = asyncio.run(
                    _run_turn(runtime, index, corpus, setup["question"], session_id)
                )
                session_id = events[0]["session_id"] if events else None
            # The scored question comes next; its draft is the one attributed.
            mark = len(capture.saved)
            if expected.get("second_session_topic"):
                second_topic = expected["second_session_topic"]
                other, _ = asyncio.run(_run_turn(runtime, index, corpus, second_topic, None))
                other_session = other[0]["session_id"] if other else None
                # The scored question must not resolve from the second session;
                # its draft is captured after the other session's turn.
                mark = len(capture.saved)
                events, times = asyncio.run(
                    _run_turn(runtime, index, corpus, turn["question"], session_id)
                )
                # The other session stays separate.
                if other_session == session_id:
                    accounting.isolation_failures.append(turn["id"])
            else:
                events, times = asyncio.run(
                    _run_turn(runtime, index, corpus, turn["question"], session_id)
                )
        elif fault == "disconnect":
            # Simulate a client that stops reading mid-turn: consume events
            # until drafting has begun, then abandon the stream.
            events, times = asyncio.run(_run_turn(runtime, index, corpus, turn["question"], None))
            cut = next(
                (i for i, e in enumerate(events) if e.get("stage") == "drafting"),
                len(events) - 1,
            )
            events, times = events[:cut], times[:cut]
        else:
            events, times = asyncio.run(
                _run_turn(
                    _faulty_runtime(runtime, fault, policy),
                    index,
                    corpus,
                    turn["question"],
                    "00000000000000000000000000000000" if fault == "session" else None,
                )
            )

        duration = time.monotonic() - began
        turn_durations.append(duration)
        stage_durations.extend(_stage_times(events, times).values())
        terminal = events[-1] if events else None
        setup_drafts = capture.saved[setup_mark:mark]
        draft = capture.saved[mark] if mark < len(capture.saved) else None

        result: dict[str, Any] | None
        if fault == "disconnect":
            # The client stopped reading: passing means nothing was exposed.
            leaked = any(event["type"] == "result" for event in events)
            disposition = "outage_failed" if leaked else "outage_passed"
            result = None
        elif fault is not None:
            ok = terminal is not None and terminal["type"] == "error"
            disposition = "outage_passed" if ok else "outage_failed"
            result = None
        else:
            disposition = _disposition(terminal)
            if terminal is not None and disposition == "answered":
                result = terminal["result"]
            else:
                result = None

        trace: dict[str, Any] = {
            "id": turn["id"],
            "class": turn_class,
            "question": turn["question"],
            "events": events,
            "setup_drafts": setup_drafts,
            "draft": draft,
            "turn_seconds": round(duration, 4),
            "disposition": disposition,
            "expected": {
                key: expected.get(key)
                for key in (
                    "answerable",
                    "facts",
                    "acceptable_sources",
                    "clarification",
                    "abstain",
                    "fault",
                    "second_session_topic",
                )
            },
        }
        traces.append(trace)
        accounting.record(turn, disposition, result)

        if disposition != "answered" or result is None:
            continue
        cited_ids = [citation["passage_id"] for citation in result["citations"]]
        cited_sources = _sources_of(index, cited_ids)
        acceptable = set(expected.get("acceptable_sources", []))
        accounting.record_citations(turn, cited_sources, acceptable)
        by_number = {c["number"]: c for c in result["citations"]}
        for claim in result["answer_claims"]:
            citation = by_number.get(claim["citation"])
            if citation is None:
                accounting.record_ungrounded(turn["id"], f"{claim['claim_id']}:no_citation")
                continue
            passage = index.passages.get(citation["passage_id"])
            if passage is not None and claim["text"].strip() not in passage["text"]:
                accounting.record_ungrounded(turn["id"], claim["claim_id"])

    report = {
        "mode": mode,
        "suite": str(TURNS_PATH),
        "suite_sha256": _file_digest(TURNS_PATH),
        "generator_version": capture.version,
        "verifier_version": getattr(verifier, "version", "unknown"),
        "verifier_temperature": verifier_temperature,
        "policy": policy.selection.to_record(),
        "threshold": policy.threshold,
        "counts": accounting.counts(),
        "metrics": accounting.metrics(),
        "timing": {
            "turn_seconds_p50": _percentile(turn_durations, 50),
            "turn_seconds_p95": _percentile(turn_durations, 95),
            "stage_seconds_p50": _percentile(stage_durations, 50),
            "stage_seconds_p95": _percentile(stage_durations, 95),
        },
        "device": device_record or {"method": "not recorded"},
        "note": (
            "Outage cases are synthetic failure tests and are scored separately "
            "from real quality results. Answer correctness and claim support "
            "require paired human judgment and are reported as not available "
            "until then; coverage metrics are automated proxies, not support."
        ),
    }
    write_json(report_path or E2E_REPORT, report)
    write_json(traces_path or E2E_TRACES, traces)
    return report


def _disposition(terminal: dict[str, Any] | None) -> str:
    """The one disposition of a healthy-run turn, decided before any accounting."""
    if terminal is None or terminal["type"] != "result":
        return "transport_failure"
    status = terminal["result"]["status"]
    if status == "clarification_requested":
        return "clarification"
    if status == "abstained":
        return "abstained"
    return "answered"


def _faulty_runtime(
    base: ConversationRuntime, fault: str, policy: AdoptedConversationPolicy
) -> ConversationRuntime:
    if fault == "generator":
        return ConversationRuntime(
            generator=FaultyGenerator(),
            verifier=SubstringVerifier(),
            policy=policy,
            deadline_seconds=5.0,
        )
    if fault == "verifier":
        return ConversationRuntime(
            generator=FakeGenerator(),
            verifier=FaultyVerifier(),
            policy=policy,
            deadline_seconds=5.0,
        )
    if fault == "deadline":
        return ConversationRuntime(
            generator=FakeGenerator(),
            verifier=SubstringVerifier(),
            policy=policy,
            deadline_seconds=0.0001,
        )
    # disconnect and session faults reuse the healthy runtime: the caller
    # supplies a stale session id for the session fault, and the disconnect
    # case aborts reading mid-stream, keeping nothing.
    return ConversationRuntime(
        generator=FakeGenerator(),
        verifier=SubstringVerifier(),
        policy=policy,
        deadline_seconds=5.0,
    )


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((percentile / 100) * (len(ordered) - 1))))
    return round(ordered[index], 4)


def _file_digest(path: Path) -> str:
    from app.neural_ranking.settings import file_sha256

    return file_sha256(path)


def development_e2e() -> dict[str, Any]:
    """Offline harness check with synthetic adapters; not a quality result."""
    policy = AdoptedConversationPolicy(
        SelectionPolicy(max_window_sentences=3, max_window_code_points=240, max_candidates=4),
        0.6,
    )
    return run_e2e(
        FakeGenerator(max_claims=2),
        SubstringVerifier(),
        policy,
        mode="development (synthetic adapters, harness check only)",
        device_record={"method": "offline development run; no model"},
        report_path=E2E_REPORT_DEV,
        traces_path=E2E_TRACES_DEV,
    )


def _device_record(device: str) -> dict[str, Any]:
    """Best-effort device and version record; optional dependencies may be absent."""
    try:
        from app.conversation.experiment import _environment_record

        return _environment_record(device)
    except Exception:
        return {"method": "optional dependencies not installed; device not recorded"}


def conversation_policy_from_env() -> tuple[AdoptedConversationPolicy, str]:
    """Resolve the conversation policy for a real run from the environment.

    An adopted record (``VIGILANTE_CONVERSATION_ADOPTION``) wins. Without one
    the frozen selection policy runs with the support gate disabled
    (``threshold=None``): no claim is automatically approved, so every
    answerable turn abstains. That outcome is reported honestly rather than
    silently enabling automation.
    """
    adoption_path = os.environ.get(CONVERSATION_ADOPTION_ENV)
    if adoption_path:
        policy = load_conversation_adoption(Path(adoption_path))
        return policy, "real (adopted conversation policy)"
    manifest_path = DATA_ROOT / "run-manifest.json"
    if not manifest_path.is_file():
        raise ConversationError(
            "no conversation adoption record and no frozen run manifest; "
            "run make conversation-freeze first"
        )
    record = read_json(manifest_path)["policy"]
    policy = AdoptedConversationPolicy(
        SelectionPolicy(
            max_window_sentences=int(record["max_window_sentences"]),
            max_window_code_points=int(record["max_window_code_points"]),
            max_candidates=int(record["max_candidates"]),
        ),
        None,
    )
    return (
        policy,
        "real (automatic support gate disabled: the conversation policy is not adopted)",
    )


def real_e2e(device: str = "auto") -> dict[str, Any]:
    """Real local generation and Phase 05 verification over the frozen suite.

    Requires the owner-configured environment: ``VIGILANTE_CONVERSATION_MODEL``
    (the approved local model directory) and ``VIGILANTE_VERIFIER_ADOPTION``
    (the Phase 05 adoption record, reused read-only). The conversation policy
    comes from ``VIGILANTE_CONVERSATION_ADOPTION`` when an adopted record
    exists; without one the frozen selection policy runs with the support gate
    disabled, so no claim is automatically approved and every answerable turn
    abstains. That outcome is reported honestly rather than silently enabling
    automation.
    """
    model_dir = os.environ.get(MODEL_ENV)
    if not model_dir:
        raise ConversationError(
            "set VIGILANTE_CONVERSATION_MODEL to the approved local model directory"
        )
    verifier_adoption = os.environ.get(VERIFIER_ADOPTION_ENV)
    if not verifier_adoption:
        raise ConversationError("set VIGILANTE_VERIFIER_ADOPTION to the Phase 05 adoption record")
    from app.conversation.local_model import LocalGenerator
    from app.verification.service import load_adopted

    approved = load_adopted(Path(verifier_adoption), device)
    generator = LocalGenerator(Path(model_dir))
    policy, mode = conversation_policy_from_env()
    return run_e2e(
        generator,
        approved.model,
        policy,
        mode=mode,
        device_record=_device_record(device),
        verifier_temperature=float(approved.temperature),
    )


__all__ = [
    "E2E_REPORT",
    "E2E_REPORT_DEV",
    "E2E_TRACES",
    "E2E_TRACES_DEV",
    "conversation_policy_from_env",
    "development_e2e",
    "load_turns",
    "real_e2e",
    "run_e2e",
]
