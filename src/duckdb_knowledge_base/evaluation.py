import json
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from duckdb_knowledge_base.rag import Answer


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    category: str
    question: str
    expected_sources: tuple[str, ...]
    expected_answer_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationRun:
    case_id: str
    answer: Answer
    latency_seconds: float
    context_chars: int
    context_limit_chars: int
    follow_up_executed: bool


@dataclass(frozen=True)
class EvaluationMetrics:
    recall_at_k: float
    reciprocal_rank: float
    expected_answer_term_rate: float
    average_latency_seconds: float
    duplicate_follow_up_count: int
    context_overflow_count: int
    follow_up_count: int


def load_evaluation_cases(path: Path) -> list[EvaluationCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases, list):
        raise TypeError("Evaluation corpus must contain a 'cases' list")

    loaded = []
    for item in cases:
        if not isinstance(item, dict):
            raise TypeError("Each evaluation case must be an object")
        loaded.append(
            EvaluationCase(
                id=str(item["id"]),
                category=str(item["category"]),
                question=str(item["question"]),
                expected_sources=tuple(str(source) for source in item["expected_sources"]),
                expected_answer_terms=tuple(
                    str(term) for term in item.get("expected_answer_terms", [])
                ),
            )
        )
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
    seen_follow_ups: set[tuple[str, str]] = set()

    for run in runs:
        case = cases_by_id[run.case_id]
        relevant = set(case.expected_sources)
        retrieved = set(run.answer.sources)
        recalls.append(len(relevant & retrieved) / len(relevant) if relevant else 1.0)

        ranked_sources = list(run.answer.sources)
        rank = next(
            (index for index, source in enumerate(ranked_sources, start=1) if source in relevant),
            None,
        )
        reciprocal_ranks.append(1 / rank if rank is not None else 0.0)

        if case.expected_answer_terms:
            answer = run.answer.text.lower()
            term_rates.append(
                sum(term.lower() in answer for term in case.expected_answer_terms)
                / len(case.expected_answer_terms)
            )

        if run.answer.follow_up_query:
            follow_up_count += 1
            key = (case.id, " ".join(run.answer.follow_up_query.lower().split()))
            if key in seen_follow_ups:
                duplicate_count += 1
            seen_follow_ups.add(key)

        if run.context_chars > run.context_limit_chars:
            overflow_count += 1

    return EvaluationMetrics(
        recall_at_k=sum(recalls) / len(recalls) if recalls else 0.0,
        reciprocal_rank=sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
        expected_answer_term_rate=sum(term_rates) / len(term_rates) if term_rates else 1.0,
        average_latency_seconds=(
            statistics.fmean(run.latency_seconds for run in runs) if runs else 0.0
        ),
        duplicate_follow_up_count=duplicate_count,
        context_overflow_count=overflow_count,
        follow_up_count=follow_up_count,
    )


def compare_evaluations(
    single_hop: EvaluationMetrics,
    two_hop: EvaluationMetrics,
) -> dict[str, float | int]:
    return {
        "single_recall_at_k": single_hop.recall_at_k,
        "two_hop_recall_at_k": two_hop.recall_at_k,
        "single_mrr": single_hop.reciprocal_rank,
        "two_hop_mrr": two_hop.reciprocal_rank,
        "single_answer_term_rate": single_hop.expected_answer_term_rate,
        "two_hop_answer_term_rate": two_hop.expected_answer_term_rate,
        "single_average_latency_seconds": single_hop.average_latency_seconds,
        "two_hop_average_latency_seconds": two_hop.average_latency_seconds,
        "duplicate_follow_up_count": two_hop.duplicate_follow_up_count,
        "context_overflow_count": two_hop.context_overflow_count,
        "two_hop_follow_up_count": two_hop.follow_up_count,
    }
