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
