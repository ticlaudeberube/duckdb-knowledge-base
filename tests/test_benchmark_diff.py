import json
from pathlib import Path

from duckdb_knowledge_base.benchmark_diff import format_diff_markdown, summarize_run


def _multi_hop_report(
    *,
    query_embed_ms: float,
    vector_fts_ms: float,
    llm_ms: float,
    recall_at_k: float,
    db_file_mb: float,
) -> dict[str, object]:
    total_ms = round(query_embed_ms + vector_fts_ms + llm_ms, 2)
    return {
        "command": "evaluate-multi-hop",
        "summary": {
            "p50_total_ms": total_ms,
            "p95_total_ms": total_ms,
            "p50_retrieval_ms": round(query_embed_ms + vector_fts_ms, 2),
            "peak_duckdb_mb": 128.0,
            "db_file_mb": db_file_mb,
        },
        "single_recall_at_k": recall_at_k,
        "single_hop_cases": [
            {
                "id": "one",
                "score": recall_at_k,
                "telemetry": {
                    "stage_ms": {
                        "query_embed_ms": query_embed_ms,
                        "vector_fts_ms": vector_fts_ms,
                        "llm_generate_ms": llm_ms,
                    },
                    "counters": {"candidate_count": 6},
                    "duckdb_memory_mb": {"TOTAL_MB": 128.0},
                    "db_file_mb": db_file_mb,
                },
            }
        ],
        "two_hop_cases": [],
    }


def test_summarize_run_reduces_multi_hop_case_lists() -> None:
    report = _multi_hop_report(
        query_embed_ms=10.0,
        vector_fts_ms=20.0,
        llm_ms=100.0,
        recall_at_k=0.5,
        db_file_mb=8.0,
    )

    summary = summarize_run(report)

    assert summary["p50_total_ms"] == 130.0
    assert summary["p50_retrieval_ms"] == 30.0
    assert summary["db_file_mb"] == 8.0
    assert summary["mean_score"] == 0.5


def test_summarize_run_reduces_nested_chat_case_lists() -> None:
    report = {
        "command": "evaluate-chat",
        "summary": {"db_file_mb": 4.0},
        "baseline": {
            "metrics": {"recall_at_k": 1.0, "reciprocal_rank": 0.9},
            "cases": [
                {
                    "id": "one",
                    "telemetry": {
                        "stage_ms": {"query_embed_ms": 5.0, "llm_generate_ms": 15.0},
                    },
                }
            ],
        },
        "contextualized": {
            "metrics": {"recall_at_k": 0.5, "reciprocal_rank": 0.4},
            "cases": [
                {
                    "id": "one",
                    "telemetry": {
                        "stage_ms": {"query_embed_ms": 7.0, "llm_generate_ms": 25.0},
                    },
                }
            ],
        },
    }

    summary = summarize_run(report)

    # The two cases total 20 ms and 32 ms; the interpolated median is 26 ms.
    assert summary["p50_total_ms"] == 26.0
    # Retrieval-only totals are 5 ms and 7 ms.
    assert summary["p50_retrieval_ms"] == 6.0
    assert summary["recall_at_k"] == 0.75
    assert summary["reciprocal_rank"] == 0.65


def test_summarize_run_reads_quality_metrics_from_the_flat_multi_hop_block() -> None:
    report = _multi_hop_report(
        query_embed_ms=10.0,
        vector_fts_ms=20.0,
        llm_ms=100.0,
        recall_at_k=0.75,
        db_file_mb=8.0,
    )
    report["single_mrr"] = 0.5

    summary = summarize_run(report)

    assert summary["recall_at_k"] == 0.75
    assert summary["reciprocal_rank"] == 0.5


def test_summarize_run_handles_a_report_without_telemetry() -> None:
    summary = summarize_run({"single_hop_cases": [{"id": "one"}], "two_hop_cases": []})

    assert summary["p50_total_ms"] == 0.0
    assert summary["mean_score"] == 0.0


def test_format_diff_markdown_renders_a_delta_table(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(
        json.dumps(
            _multi_hop_report(
                query_embed_ms=10.0,
                vector_fts_ms=20.0,
                llm_ms=70.0,
                recall_at_k=1.0,
                db_file_mb=8.0,
            )
        ),
        encoding="utf-8",
    )
    candidate_path.write_text(
        json.dumps(
            _multi_hop_report(
                query_embed_ms=10.0,
                vector_fts_ms=20.0,
                llm_ms=90.0,
                recall_at_k=0.5,
                db_file_mb=9.0,
            )
        ),
        encoding="utf-8",
    )

    table = format_diff_markdown(str(baseline_path), str(candidate_path))

    assert "| Metric | Baseline | Candidate | Delta |" in table
    assert "`p50_total_ms` | 100.0 | 120.0 | +20.0" in table
    assert "`db_file_mb` | 8.0 | 9.0 | +1.0" in table
    assert "`mean_score` | 1.0 | 0.5 | -0.5" in table
