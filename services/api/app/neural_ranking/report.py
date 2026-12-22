"""Shareable aggregate summary: numbers only, no query or passage text."""

from __future__ import annotations

from typing import Any


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Neural ranking aggregate summary",
        "",
        f"Status: {report['status']}. Backend: {report['backend']}. "
        f"Corpus: {report['corpus_kind']}. Device: {report['device']}.",
    ]
    if report["backend"] == "fake":
        lines += ["", "Fake backends exercise contracts only and are not research evidence."]
    for split, result in report["splits"].items():
        summary = result["summary"]
        label = " (exploratory, not evidence of generalization)" if split == "held_out" else ""
        lines += [
            "",
            f"## {split}{label}",
            "",
            f"Answerable {summary['answerable_evaluated']}, controls "
            f"{summary['controls_evaluated']}, missing all positives "
            f"{summary['queries_missing_all_positives']}, oracle nDCG@10 "
            f"{_number(summary['oracle_ndcg_at_10'])}.",
            f"Frozen candidate digest `{result['candidates']['digest']}`.",
            "",
            "| Retriever | recall@10 | recall@50 | nDCG@10 |",
            "| --- | --- | --- | --- |",
        ]
        for name, values in summary["retrieval"].items():
            lines.append(
                f"| {name} | {_number(values['recall_at_10'])} | "
                f"{_number(values['recall_at_50'])} | {_number(values['ndcg_at_10'])} |"
            )
        lines += [
            "",
            "| Arm | nDCG@10 | recall@10 | grade-2 top | judged@10 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, values in summary["arms"].items():
            lines.append(
                f"| {name} | {_number(values['ndcg_at_10'])} | {_number(values['recall_at_10'])} "
                f"| {_number(values['grade2_top_hit_rate'])} "
                f"| {_number(values['judged_coverage_at_10'])} |"
            )
        lines += ["", "| Paired | mean nDCG delta | W/T/L |", "| --- | --- | --- |"]
        for name, values in summary["paired"].items():
            lines.append(
                f"| {name} | {_number(values['mean_ndcg_delta'])} | "
                f"{values['wins']}/{values['ties']}/{values['losses']} |"
            )
    if report.get("latency_ms"):
        lines += ["", "## Warm latency", "", "| Stage | p50 ms | p95 ms |", "| --- | --- | --- |"]
        for name, values in report["latency_ms"].items():
            lines.append(f"| {name} | {values['p50_ms']:.2f} | {values['p95_ms']:.2f} |")
    return "\n".join(lines) + "\n"
