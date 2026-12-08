import json
from pathlib import Path

from duckdb_knowledge_base.audit import IngestionAudit
from duckdb_knowledge_base.store import ChunkStore


def test_ingestion_audit_reports_indexed_and_quarantined_documents(tmp_path: Path) -> None:
    database_path = tmp_path / "audit.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        store.record_indexed_document(
            source="good.pdf",
            sha256_hash="good",
            mtime_ns=10,
            file_size=100,
            chunk_count=2,
            backend="pymupdf",
            quality_score=0.9,
            review_status="APPROVED",
        )
        store.record_indexed_document(
            source="bad.pdf",
            sha256_hash="bad",
            mtime_ns=20,
            file_size=200,
            chunk_count=0,
            backend="pymupdf",
            quality_score=0.2,
            review_status="NEEDS_REVIEW",
            quality_reasons="2 table block(s) are missing a header separator row",
        )

        audit = IngestionAudit(store, database_path)
        overview = audit.overview()
        documents = audit.documents()

    assert overview.source_count == 2
    assert overview.active_count == 1
    assert overview.quarantined_count == 1
    assert overview.average_chunk_chars >= 0
    assert {document.source for document in documents} == {"good.pdf", "bad.pdf"}
    quarantined = next(document for document in documents if document.source == "bad.pdf")
    assert "table block" in quarantined.quality_reasons


def test_ingestion_audit_lists_persisted_evaluation_runs(tmp_path: Path) -> None:
    database_path = tmp_path / "audit-evaluation.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        store.record_evaluation_run(
            {
                "command": "evaluate-multi-hop",
                "single_recall_at_k": 0.85,
                "single_mrr": 0.75,
                "single_answer_term_rate": 0.65,
                "single_average_latency_seconds": 8.5,
                "summary": {
                    "p50_retrieval_ms": 90,
                    "p95_retrieval_ms": 180,
                    "peak_duckdb_mb": 15,
                    "db_file_mb": 25,
                },
            },
            "docs/evaluations/test.json",
        )

        audit = IngestionAudit(store, database_path)
        runs = audit.evaluation_runs()

    assert len(runs) == 1
    assert runs[0].recall_at_k == 0.85
    assert runs[0].reciprocal_rank == 0.75


def test_ingestion_audit_falls_back_to_benchmark_json(tmp_path: Path, monkeypatch) -> None:
    benchmark_dir = tmp_path / "benchmarks"
    benchmark_dir.mkdir()
    (benchmark_dir / "baseline.json").write_text(
        json.dumps(
            {
                "single_recall_at_k": 0.875,
                "single_mrr": 0.65625,
                "single_answer_term_rate": 0.5625,
                "single_average_latency_seconds": 53.2,
                "summary": {
                    "p50_retrieval_ms": 145.0,
                    "p95_retrieval_ms": 272.0,
                    "peak_duckdb_mb": 18.25,
                    "db_file_mb": 27.01,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    database_path = tmp_path / "data" / "audit.duckdb"
    database_path.parent.mkdir()
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        runs = IngestionAudit(store, database_path).evaluation_runs()

    assert len(runs) == 1
    assert runs[0].run_type == "report:baseline.json"
    assert runs[0].recall_at_k == 0.875
