import json
from pathlib import Path

import pytest

from duckdb_knowledge_base.evaluation import (
    EvaluationCase,
    EvaluationMessage,
    EvaluationRun,
    calculate_metrics,
    compare_evaluations,
    load_evaluation_cases,
)
from duckdb_knowledge_base.rag import Answer


def test_repository_evaluation_corpus_covers_chat_context_and_multiple_sources() -> None:
    corpus = Path(__file__).parents[1] / "docs/evaluations/multi-hop-corpus.json"

    cases = load_evaluation_cases(corpus)

    assert {case.category for case in cases} >= {
        "pronoun-resolution",
        "multiple-sources",
        "unanswerable",
        "keyword-only",
        "semantic-only",
        "mixed",
        "two-hop",
    }
    assert any(case.history for case in cases)
    assert any(len(case.expected_sources) > 1 for case in cases)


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
    assert comparison["latency_delta_seconds"] == pytest.approx(0.2)
    assert comparison["latency_change_percent"] == pytest.approx(200)


def test_evaluation_loads_conversation_history(tmp_path) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "pronoun",
                        "category": "pronoun-resolution",
                        "question": "How many employees does it have?",
                        "history": [{"role": "assistant", "content": "Ada founded Example Corp."}],
                        "expected_sources": ["employees.pdf"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    [case] = load_evaluation_cases(corpus)

    assert case.history == (
        EvaluationMessage(role="assistant", content="Ada founded Example Corp."),
    )


def test_metrics_match_source_basenames_and_count_executed_duplicate_queries() -> None:
    cases = [
        EvaluationCase(
            id="pronoun",
            category="pronoun-resolution",
            question="How many employees does it have?",
            expected_sources=("employees.pdf",),
        )
    ]
    runs = [
        EvaluationRun(
            case_id="pronoun",
            answer=Answer(
                text="Example Corp has 500 employees.",
                sources=["/index/docs/employees.pdf"],
                rewritten_query="Employee count of Example Corp",
                follow_up_query="employee count of example corp!",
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
    assert metrics.rewrite_count == 1
    assert metrics.follow_up_count == 1
    assert metrics.duplicate_follow_up_count == 1


def test_unanswerable_cases_do_not_skew_source_retrieval_metrics() -> None:
    cases = [
        EvaluationCase(
            id="answerable",
            category="fact",
            question="Question",
            expected_sources=("wanted.pdf",),
        ),
        EvaluationCase(
            id="unanswerable",
            category="unanswerable",
            question="Question",
            expected_sources=(),
        ),
    ]
    runs = [
        EvaluationRun(
            case_id="answerable",
            answer=Answer(text="Answer", sources=["/index/wanted.pdf"]),
            latency_seconds=0.1,
            context_chars=10,
            context_limit_chars=100,
            follow_up_executed=False,
        ),
        EvaluationRun(
            case_id="unanswerable",
            answer=Answer(text="Unknown", sources=["irrelevant.pdf"]),
            latency_seconds=0.1,
            context_chars=10,
            context_limit_chars=100,
            follow_up_executed=False,
        ),
    ]

    metrics = calculate_metrics(cases, runs)

    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == 1.0
