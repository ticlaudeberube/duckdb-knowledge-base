from dataclasses import dataclass
from pathlib import Path
from typing import Any

from duckdb_knowledge_base.store import ChunkStore


@dataclass(frozen=True)
class AuditOverview:
    chunk_count: int
    source_count: int
    active_count: int
    quarantined_count: int
    extraction_count: int
    database_file_mb: float
    average_chunk_chars: float
    min_chunk_chars: int
    max_chunk_chars: int
    duplicate_chunk_count: int
    short_chunk_count: int
    failed_extraction_count: int


@dataclass(frozen=True)
class DocumentAuditRow:
    source: str
    chunk_count: int
    backend: str | None
    agent_profile: str | None
    quality_score: float
    is_active: bool
    review_status: str
    ingestion_ms: int
    quality_reasons: str
    indexed_at: Any


class IngestionAudit:
    """Read-only ingestion and quality queries for operators."""

    def __init__(self, store: ChunkStore, database_path: Path) -> None:
        self._store = store
        self._database_path = database_path

    def overview(self) -> AuditOverview:
        chunk_count, _chunk_source_count = self._store.stats()
        source_count = int(
            self._store.connection.execute("SELECT COUNT(*) FROM indexed_documents").fetchone()[0]
        )
        active_count = int(
            self._store.connection.execute(
                "SELECT COUNT(*) FROM indexed_documents WHERE is_active = TRUE"
            ).fetchone()[0]
        )
        quarantined_count = int(
            self._store.connection.execute(
                "SELECT COUNT(*) FROM indexed_documents WHERE review_status = 'NEEDS_REVIEW'"
            ).fetchone()[0]
        )
        extraction_count = int(
            self._store.connection.execute("SELECT COUNT(*) FROM extracted_documents").fetchone()[0]
        )
        size_mb = (
            round(self._database_path.stat().st_size / (1024.0 * 1024.0), 2)
            if self._database_path.exists()
            else 0.0
        )
        chunk_stats = self._store.connection.execute(
            """
            SELECT
                COALESCE(AVG(length(content)), 0),
                COALESCE(MIN(length(content)), 0),
                COALESCE(MAX(length(content)), 0)
            FROM chunks
            """
        ).fetchone()
        duplicate_chunk_count = int(
            self._store.connection.execute(
                """
                SELECT COUNT(*) - COUNT(DISTINCT content)
                FROM chunks
                """
            ).fetchone()[0]
        )
        short_chunk_count = int(
            self._store.connection.execute(
                "SELECT COUNT(*) FROM chunks WHERE length(content) < 100"
            ).fetchone()[0]
        )
        failed_extraction_count = int(
            self._store.connection.execute(
                """
                SELECT COUNT(*) FROM indexed_documents
                WHERE review_status = 'FAILED_EXTRACTION'
                """
            ).fetchone()[0]
        )
        return AuditOverview(
            chunk_count=chunk_count,
            source_count=source_count,
            active_count=active_count,
            quarantined_count=quarantined_count,
            extraction_count=extraction_count,
            database_file_mb=size_mb,
            average_chunk_chars=round(float(chunk_stats[0]), 1),
            min_chunk_chars=int(chunk_stats[1]),
            max_chunk_chars=int(chunk_stats[2]),
            duplicate_chunk_count=duplicate_chunk_count,
            short_chunk_count=short_chunk_count,
            failed_extraction_count=failed_extraction_count,
        )

    def documents(self) -> list[DocumentAuditRow]:
        return [
            DocumentAuditRow(
                source=str(row[0]),
                chunk_count=int(row[4]),
                backend=str(row[5]) if row[5] is not None else None,
                agent_profile=str(row[6]) if row[6] is not None else None,
                ingestion_ms=int(row[8]),
                quality_reasons=str(row[9]),
                quality_score=float(row[10]),
                is_active=bool(row[11]),
                review_status=str(row[12]),
                indexed_at=row[13],
            )
            for row in self._store.list_indexed_documents()
        ]

    def extractions(self) -> list[tuple]:
        return self._store.list_extractions()
