"""Compare two evaluation reports and render a Markdown delta table.

The two evaluation commands produce different report shapes:

* ``evaluate-multi-hop`` writes a flat top level with ``single_hop_cases`` and
  ``two_hop_cases``;
* ``evaluate-chat`` writes a nested ``baseline`` / ``contextualized`` structure
  whose sections each carry a ``cases`` list.

Both are reduced to a flat list of case dictionaries so a single comparison
works for either artifact.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from duckdb_knowledge_base.evaluation import stage_totals
from duckdb_knowledge_base.telemetry import percentile

__all__ = [
    "format_diff_markdown",
    "summarize_run",
]

#: Metrics rendered in the delta table, in display order.
METRIC_ORDER = (
    "mean_score",
    "recall_at_k",
    "reciprocal_rank",
    "p50_total_ms",
    "p95_total_ms",
    "mean_total_ms",
    "p50_retrieval_ms",
    "p95_retrieval_ms",
    "peak_duckdb_mb",
    "db_file_mb",
)


def _iter_case_lists(report: dict[str, Any]):
    """Yield every per-case list present in either report shape."""
    if "single_hop_cases" in report or "two_hop_cases" in report:
        for key in ("single_hop_cases", "two_hop_cases"):
            cases = report.get(key)
            if isinstance(cases, list):
                yield cases
        return
    for key in ("baseline", "contextualized"):
        section = report.get(key)
        if isinstance(section, dict):
            cases = section.get("cases")
            if isinstance(cases, list):
                yield cases


def _report_cases(report: dict[str, Any]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for case_list in _iter_case_lists(report):
        cases.extend(case for case in case_list if isinstance(case, dict))
    return cases


#: Quality metric keys in the flat `evaluate-multi-hop` comparison block.
MULTI_HOP_METRIC_KEYS = {
    "recall_at_k": "single_recall_at_k",
    "reciprocal_rank": "single_mrr",
}


def _collect_metric_values(report: dict[str, Any]) -> dict[str, list[float]]:
    """Collect quality metrics from every metrics block in the report.

    The flat `evaluate-multi-hop` report stores its quality metrics in the
    comparison block under `single_recall_at_k` and `single_mrr`; the nested
    `evaluate-chat` report stores them in each section's `metrics` block.
    """
    values: dict[str, list[float]] = {"recall_at_k": [], "reciprocal_rank": []}
    blocks: list[dict[str, Any]] = []
    summary = report.get("summary")
    if isinstance(summary, dict):
        blocks.append(summary)
    for key in ("baseline", "contextualized"):
        section = report.get(key)
        if isinstance(section, dict):
            metrics = section.get("metrics")
            if isinstance(metrics, dict):
                blocks.append(metrics)
    for block in blocks:
        for metric in ("recall_at_k", "reciprocal_rank"):
            if metric in block:
                values[metric].append(float(block[metric]))
    for metric, flat_key in MULTI_HOP_METRIC_KEYS.items():
        if flat_key in report:
            values[metric].append(float(report[flat_key]))
    return values


def summarize_run(report: dict[str, Any]) -> dict[str, float]:
    """Reduce one evaluation report to the comparable summary metrics."""
    cases = _report_cases(report)

    total_ms: list[float] = []
    retrieval_ms: list[float] = []
    scores: list[float] = []

    for case in cases:
        telemetry = case.get("telemetry")
        total, retrieval = stage_totals(telemetry if isinstance(telemetry, dict) else None)
        total_ms.append(total)
        retrieval_ms.append(retrieval)
        if "score" in case:
            scores.append(float(case["score"]))

    metrics = _collect_metric_values(report)
    summary = report.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    sys_mem = float(summary.get("peak_duckdb_mb", 0.0))
    db_mb = float(summary.get("db_file_mb", 0.0))

    return {
        "mean_score": round(statistics.fmean(scores), 4) if scores else 0.0,
        "recall_at_k": (
            round(statistics.fmean(metrics["recall_at_k"]), 4) if metrics["recall_at_k"] else 0.0
        ),
        "reciprocal_rank": (
            round(statistics.fmean(metrics["reciprocal_rank"]), 4)
            if metrics["reciprocal_rank"]
            else 0.0
        ),
        "p50_total_ms": percentile(total_ms, 50),
        "p95_total_ms": percentile(total_ms, 95),
        "mean_total_ms": round(statistics.fmean(total_ms), 2) if total_ms else 0.0,
        "p50_retrieval_ms": percentile(retrieval_ms, 50),
        "p95_retrieval_ms": percentile(retrieval_ms, 95),
        "peak_duckdb_mb": sys_mem,
        "db_file_mb": db_mb,
    }


def format_diff_markdown(base_path: str, cand_path: str) -> str:
    """Render a Markdown delta table comparing two evaluation reports."""
    base = summarize_run(json.loads(Path(base_path).read_text(encoding="utf-8")))
    cand = summarize_run(json.loads(Path(cand_path).read_text(encoding="utf-8")))

    lines = [
        "| Metric | Baseline | Candidate | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for key in METRIC_ORDER:
        base_value = base.get(key, 0.0)
        cand_value = cand.get(key, 0.0)
        delta = round(cand_value - base_value, 4)
        sign = "+" if delta > 0 else ""
        lines.append(f"| `{key}` | {base_value} | {cand_value} | {sign}{delta} |")

    return "\n".join(lines)
