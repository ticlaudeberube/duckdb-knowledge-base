from duckdb_knowledge_base.evaluation import (
    EvaluationCase,
    EvaluationRun,
    calculate_metrics,
    compare_evaluations,
)
from duckdb_knowledge_base.rag import Answer


def test_evaluation_metrics_report_recall_mrr_and_follow_up_stops() -> None:
    cases = [
        EvaluationCase(
            id="one",
            category="two-hop",
            question="Question",
            expected_sources=("source-a.pdf",),
            expected_answer_terms=("answer",),
        )
    ]
    runs = [
        EvaluationRun(
            case_id="one",
            answer=Answer(
                text="The answer",
                sources=["source-a.pdf"],
                chunk_ids=[1],
                follow_up_query="duplicate follow-up",
                context_chars=100,
            ),
            latency_seconds=0.25,
            context_chars=100,
            context_limit_chars=200,
            follow_up_executed=True,
        )
    ]

    metrics = calculate_metrics(cases, runs)

    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == 1.0
    assert metrics.expected_answer_term_rate == 1.0
    assert metrics.follow_up_count == 1
    assert metrics.context_overflow_count == 0


def test_evaluation_comparison_reports_baseline_and_two_hop() -> None:
    cases = [
        EvaluationCase(
            id="one",
            category="two-hop",
            question="Question",
            expected_sources=("source-a.pdf",),
        )
    ]
    single_runs = [
        EvaluationRun(
            case_id="one",
            answer=Answer(text="one", sources=["wrong.pdf"]),
            latency_seconds=0.1,
            context_chars=50,
            context_limit_chars=200,
            follow_up_executed=False,
        )
    ]
    two_hop_runs = [
        EvaluationRun(
            case_id="one",
            answer=Answer(
                text="two",
                sources=["source-a.pdf"],
                follow_up_query="second lookup",
                context_chars=150,
            ),
            latency_seconds=0.3,
            context_chars=150,
            context_limit_chars=200,
            follow_up_executed=True,
        )
    ]

    single = calculate_metrics(cases, single_runs)
    two_hop = calculate_metrics(cases, two_hop_runs)
    comparison = compare_evaluations(single, two_hop)

    assert comparison["single_recall_at_k"] == 0.0
    assert comparison["two_hop_recall_at_k"] == 1.0
    assert comparison["two_hop_follow_up_count"] == 1
