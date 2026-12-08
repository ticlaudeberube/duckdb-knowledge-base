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
        return AuditOverview(
            chunk_count=chunk_count,
            source_count=source_count,
            active_count=active_count,
            quarantined_count=quarantined_count,
            extraction_count=extraction_count,
            database_file_mb=size_mb,
        )

    def documents(self) -> list[DocumentAuditRow]:
        return [
            DocumentAuditRow(
                source=str(row[0]),
                chunk_count=int(row[4]),
                backend=str(row[5]) if row[5] is not None else None,
                agent_profile=str(row[6]) if row[6] is not None else None,
                quality_score=float(row[9]),
                is_active=bool(row[10]),
                review_status=str(row[11]),
                ingestion_ms=int(row[8]),
                indexed_at=row[12],
            )
            for row in self._store.list_indexed_documents()
        ]

    def extractions(self) -> list[tuple]:
        return self._store.list_extractions()
