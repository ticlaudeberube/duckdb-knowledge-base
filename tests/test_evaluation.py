import json
from pathlib import Path

import pytest

from duckdb_knowledge_base.evaluation import (
    EvaluationCase,
    EvaluationMessage,
    EvaluationRun,
    calculate_metrics,
    compare_evaluations,
    evaluation_case_results,
    load_evaluation_cases,
    stage_totals,
    telemetry_summary,
)
from duckdb_knowledge_base.rag import Answer


def test_repository_evaluation_corpus_covers_real_sources_and_multiple_sources() -> None:
    corpus = Path(__file__).parents[1] / "docs/evaluations/multi-hop-corpus.json"

    cases = load_evaluation_cases(corpus)

    assert {case.category for case in cases} >= {"standalone-question", "multiple-sources"}
    assert any(len(case.expected_sources) > 1 for case in cases)

    repository_root = Path(__file__).parents[1]
    for case in cases:
        for source in case.expected_sources:
            assert (repository_root / "data" / "ingestion" / source).is_file()


def test_golden_retrieval_corpus_is_complete_and_grounded() -> None:
    repository_root = Path(__file__).parents[1]
    fixture_dir = repository_root / "tests" / "fixtures" / "golden_corpus"
    corpus_path = fixture_dir / "golden_questions.json"
    payload = json.loads(corpus_path.read_text(encoding="utf-8"))
    cases = payload["cases"]

    assert payload["version"] == "2.0.0"
    assert payload["mode"] == "local_ingestion"
    assert payload["source_root"] == "../../../data/ingestion"
    assert 20 <= len(cases) <= 30
    assert len({case["id"] for case in cases}) == len(cases)
    assert any(case["category"] == "single-hop" for case in cases)
    assert any(case["category"] == "multi-hop" for case in cases)

    for case in cases:
        assert case["question"].strip()
        assert case["expected_sources"]
        assert case["required_snippets"]
        assert case["expected_answer_terms"]
        for source in case["expected_sources"]:
            source_path = repository_root / "data" / "ingestion" / source
            assert source_path.is_file(), f"Missing local ingestion source: {source}"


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


def test_evaluation_case_results_include_per_case_telemetry() -> None:
    cases = [
        EvaluationCase(
            id="one",
            category="fact",
            question="Question",
            expected_sources=("source-a.pdf",),
        )
    ]
    runs = [
        EvaluationRun(
            case_id="one",
            answer=Answer(text="The answer", sources=["source-a.pdf"], context_chars=100),
            latency_seconds=0.25,
            context_chars=100,
            context_limit_chars=200,
            follow_up_executed=False,
            telemetry={
                "stage_ms": {"query_embed_ms": 5.0, "llm_generate_ms": 15.0},
                "counters": {"candidate_count": 6},
                "duckdb_memory_mb": {"TOTAL_MB": 64.0},
                "db_file_mb": 2.0,
            },
        )
    ]

    [result] = evaluation_case_results(cases, runs)

    assert result["telemetry"]["stage_ms"]["query_embed_ms"] == 5.0
    assert result["telemetry"]["counters"]["candidate_count"] == 6


def test_telemetry_summary_reports_percentiles_and_memory() -> None:
    runs = [
        EvaluationRun(
            case_id=f"case-{index}",
            answer=Answer(text="Answer", sources=["source-a.pdf"], context_chars=10),
            latency_seconds=0.1,
            context_chars=10,
            context_limit_chars=100,
            follow_up_executed=False,
            telemetry={
                "stage_ms": {
                    "query_embed_ms": 10.0,
                    "vector_fts_ms": 20.0,
                    "llm_generate_ms": 100.0,
                },
                "counters": {},
                "duckdb_memory_mb": {"TOTAL_MB": 64.0},
                "db_file_mb": 3.0,
            },
        )
        for index in range(3)
    ]

    summary = telemetry_summary(runs)

    assert summary["p50_total_ms"] == 130.0
    assert summary["p50_retrieval_ms"] == 30.0
    assert summary["peak_duckdb_mb"] == 64.0
    assert summary["db_file_mb"] == 3.0
    assert summary["llm_generate_ms_mean"] == 100.0


def test_stage_totals_separates_retrieval_from_answer_generation() -> None:
    total, retrieval = stage_totals({"stage_ms": {"query_embed_ms": 10.0, "llm_generate_ms": 40.0}})

    assert total == 50.0
    assert retrieval == 10.0


def test_stage_totals_tolerates_a_missing_telemetry_block() -> None:
    assert stage_totals(None) == (0.0, 0.0)
    assert stage_totals({"stage_ms": "not-a-dict"}) == (0.0, 0.0)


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
