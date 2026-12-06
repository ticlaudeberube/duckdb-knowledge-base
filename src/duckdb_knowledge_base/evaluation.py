import json
import re
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from duckdb_knowledge_base.rag import Answer
from duckdb_knowledge_base.telemetry import percentile


@dataclass(frozen=True)
class EvaluationMessage:
    role: str
    content: str


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    category: str
    question: str
    expected_sources: tuple[str, ...]
    expected_answer_terms: tuple[str, ...] = ()
    history: tuple[EvaluationMessage, ...] = ()


@dataclass(frozen=True)
class EvaluationRun:
    case_id: str
    answer: Answer
    latency_seconds: float
    context_chars: int
    context_limit_chars: int
    follow_up_executed: bool
    telemetry: dict[str, object] | None = None


@dataclass(frozen=True)
class EvaluationMetrics:
    recall_at_k: float
    reciprocal_rank: float
    expected_answer_term_rate: float
    average_latency_seconds: float
    duplicate_follow_up_count: int
    context_overflow_count: int
    follow_up_count: int
    rewrite_count: int


def load_evaluation_cases(path: Path) -> list[EvaluationCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases, list):
        raise TypeError("Evaluation corpus must contain a 'cases' list")

    loaded = []
    for item in cases:
        if not isinstance(item, dict):
            raise TypeError("Each evaluation case must be an object")
        if not isinstance(item.get("id"), str) or not item["id"].strip():
            raise TypeError("Each evaluation case must have a non-empty string id")
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise TypeError(f"Question for case {item['id']!r} must be a non-empty string")
        expected_sources = item.get("expected_sources")
        if not isinstance(expected_sources, list) or not all(
            isinstance(source, str) and source.strip() for source in expected_sources
        ):
            raise TypeError(f"Expected sources for case {item['id']!r} must be a string list")
        expected_terms = item.get("expected_answer_terms", [])
        if not isinstance(expected_terms, list) or not all(
            isinstance(term, str) and term.strip() for term in expected_terms
        ):
            raise TypeError(f"Expected answer terms for case {item['id']!r} must be a string list")
        history_items = item.get("history", [])
        if not isinstance(history_items, list):
            raise TypeError(f"History for case {item.get('id')!r} must be a list")
        history = []
        for message in history_items:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise TypeError(
                    f"History for case {item.get('id')!r} must contain "
                    "non-empty user/assistant messages"
                )
            history.append(EvaluationMessage(message["role"], message["content"]))
        loaded.append(
            EvaluationCase(
                id=str(item["id"]),
                category=str(item.get("category", "unspecified")),
                question=str(item["question"]),
                expected_sources=tuple(expected_sources),
                expected_answer_terms=tuple(expected_terms),
                history=tuple(history),
            )
        )
    case_ids = [case.id for case in loaded]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Evaluation case ids must be unique")
    return loaded


def run_evaluation(
    cases: list[EvaluationCase],
    ask: Callable[[EvaluationCase], Answer],
    *,
    context_limit_chars: Callable[[EvaluationCase], int],
) -> list[EvaluationRun]:
    runs = []
    for case in cases:
        started = perf_counter()
        answer = ask(case)
        latency = perf_counter() - started
        runs.append(
            EvaluationRun(
                case_id=case.id,
                answer=answer,
                latency_seconds=latency,
                context_chars=answer.context_chars or 0,
                context_limit_chars=context_limit_chars(case),
                follow_up_executed=answer.follow_up_query is not None,
            )
        )
    return runs


def calculate_metrics(
    cases: list[EvaluationCase],
    runs: list[EvaluationRun],
) -> EvaluationMetrics:
    cases_by_id = {case.id: case for case in cases}
    recalls = []
    reciprocal_ranks = []
    term_rates = []
    duplicate_count = 0
    overflow_count = 0
    follow_up_count = 0
    rewrite_count = 0

    for run in runs:
        case = cases_by_id[run.case_id]
        relevant = {_source_key(source) for source in case.expected_sources}
        if relevant:
            retrieved = {_source_key(source) for source in run.answer.sources}
            recalls.append(len(relevant & retrieved) / len(relevant))
            rank = next(
                (
                    index
                    for index, source in enumerate(run.answer.sources, start=1)
                    if _source_key(source) in relevant
                ),
                None,
            )
            reciprocal_ranks.append(1 / rank if rank is not None else 0.0)

        if case.expected_answer_terms:
            answer = run.answer.text.lower()
            term_rates.append(
                sum(term.lower() in answer for term in case.expected_answer_terms)
                / len(case.expected_answer_terms)
            )

        if run.follow_up_executed:
            follow_up_count += 1
            initial_query = run.answer.rewritten_query or case.question
            follow_up_query = run.answer.follow_up_query
            if follow_up_query and _normalize_query(follow_up_query) == _normalize_query(
                initial_query
            ):
                duplicate_count += 1

        if run.answer.rewritten_query:
            rewrite_count += 1

        if run.context_chars > run.context_limit_chars:
            overflow_count += 1

    return EvaluationMetrics(
        recall_at_k=statistics.fmean(recalls) if recalls else 0.0,
        reciprocal_rank=statistics.fmean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        expected_answer_term_rate=sum(term_rates) / len(term_rates) if term_rates else 1.0,
        average_latency_seconds=(
            statistics.fmean(run.latency_seconds for run in runs) if runs else 0.0
        ),
        duplicate_follow_up_count=duplicate_count,
        context_overflow_count=overflow_count,
        follow_up_count=follow_up_count,
        rewrite_count=rewrite_count,
    )


def _source_key(source: str) -> str:
    return source.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].casefold()


def _normalize_query(query: str) -> str:
    return re.sub(r"\W+", " ", query.casefold()).strip()


def latency_comparison(
    baseline: EvaluationMetrics,
    candidate: EvaluationMetrics,
) -> dict[str, float | None]:
    delta = candidate.average_latency_seconds - baseline.average_latency_seconds
    change_percent = (
        delta / baseline.average_latency_seconds * 100 if baseline.average_latency_seconds else None
    )
    return {
        "delta_seconds": delta,
        "change_percent": change_percent,
    }


def evaluation_case_results(
    cases: list[EvaluationCase],
    runs: list[EvaluationRun],
) -> list[dict[str, object]]:
    cases_by_id = {case.id: case for case in cases}
    results = []
    for run in runs:
        case = cases_by_id[run.case_id]
        matched_terms = [
            term
            for term in case.expected_answer_terms
            if term.casefold() in run.answer.text.casefold()
        ]
        results.append(
            {
                "id": case.id,
                "category": case.category,
                "question": case.question,
                "history": [asdict(message) for message in case.history],
                "expected_sources": list(case.expected_sources),
                "retrieved_sources": run.answer.sources,
                "expected_answer_terms": list(case.expected_answer_terms),
                "matched_answer_terms": matched_terms,
                "answer": run.answer.text,
                "rewritten_query": run.answer.rewritten_query,
                "follow_up_query": run.answer.follow_up_query,
                "follow_up_executed": run.follow_up_executed,
                "latency_seconds": run.latency_seconds,
                "context_chars": run.context_chars,
                "context_limit_chars": run.context_limit_chars,
                "telemetry": run.telemetry or run.answer.telemetry or {},
            }
        )
    return results


def stage_totals(telemetry: dict[str, object] | None) -> tuple[float, float]:
    """Return ``(total_ms, retrieval_ms)`` for one telemetry block.

    ``retrieval_ms`` excludes answer generation so that retrieval-side latency
    can be compared independently of the local chat model.
    """
    if not isinstance(telemetry, dict):
        return 0.0, 0.0
    stage_ms = telemetry.get("stage_ms")
    if not isinstance(stage_ms, dict):
        return 0.0, 0.0
    total = sum(float(value) for value in stage_ms.values())
    llm = float(stage_ms.get("llm_generate_ms", 0.0))
    return round(total, 2), round(max(0.0, total - llm), 2)


def telemetry_summary(runs: list[EvaluationRun]) -> dict[str, float]:
    """Aggregate stage timings, counters, and memory footprint for one run set."""
    totals: list[float] = []
    retrievals: list[float] = []
    stage_totals_by_stage: dict[str, list[float]] = {}
    memory_mb = 0.0
    db_file_mb = 0.0

    for run in runs:
        total, retrieval = stage_totals(run.telemetry or run.answer.telemetry)
        totals.append(total)
        retrievals.append(retrieval)
        telemetry = run.telemetry or run.answer.telemetry
        if not isinstance(telemetry, dict):
            continue
        stage_ms = telemetry.get("stage_ms")
        if isinstance(stage_ms, dict):
            for stage, value in stage_ms.items():
                stage_totals_by_stage.setdefault(str(stage), []).append(float(value))
        duckdb_memory = telemetry.get("duckdb_memory_mb")
        if isinstance(duckdb_memory, dict):
            memory_mb = max(memory_mb, float(duckdb_memory.get("TOTAL_MB", 0.0)))
        db_file_mb = max(db_file_mb, float(telemetry.get("db_file_mb", 0.0)))

    summary: dict[str, float] = {
        "p50_total_ms": percentile(totals, 50),
        "p95_total_ms": percentile(totals, 95),
        "mean_total_ms": round(statistics.fmean(totals), 2) if totals else 0.0,
        "p50_retrieval_ms": percentile(retrievals, 50),
        "p95_retrieval_ms": percentile(retrievals, 95),
        "peak_duckdb_mb": round(memory_mb, 2),
        "db_file_mb": round(db_file_mb, 2),
    }
    for stage, values in sorted(stage_totals_by_stage.items()):
        summary[f"{stage}_mean"] = round(statistics.fmean(values), 2)
    return summary


def compare_evaluations(
    single_hop: EvaluationMetrics,
    two_hop: EvaluationMetrics,
) -> dict[str, float | int | None]:
    latency = latency_comparison(single_hop, two_hop)
    return {
        "single_recall_at_k": single_hop.recall_at_k,
        "two_hop_recall_at_k": two_hop.recall_at_k,
        "single_mrr": single_hop.reciprocal_rank,
        "two_hop_mrr": two_hop.reciprocal_rank,
        "single_answer_term_rate": single_hop.expected_answer_term_rate,
        "two_hop_answer_term_rate": two_hop.expected_answer_term_rate,
        "single_average_latency_seconds": single_hop.average_latency_seconds,
        "two_hop_average_latency_seconds": two_hop.average_latency_seconds,
        "latency_delta_seconds": latency["delta_seconds"],
        "latency_change_percent": latency["change_percent"],
        "duplicate_follow_up_count": two_hop.duplicate_follow_up_count,
        "context_overflow_count": two_hop.context_overflow_count,
        "two_hop_follow_up_count": two_hop.follow_up_count,
        "single_rewrite_count": single_hop.rewrite_count,
        "two_hop_rewrite_count": two_hop.rewrite_count,
    }
