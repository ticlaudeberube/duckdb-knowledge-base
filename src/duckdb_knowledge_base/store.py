from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self, TypeAlias

import duckdb

ChunkRow: TypeAlias = tuple[str, str, list[float]]
SearchResult: TypeAlias = tuple[str, str, float]


@dataclass(frozen=True)
class ChunkSearchResult:
    chunk_id: int
    source: str
    content: str
    score: float


@dataclass(frozen=True)
class RetrievalFilter:
    doc_types: tuple[str, ...] = ()
    min_quality: float = 0.0
    include_inactive: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_quality <= 1.0:
            raise ValueError("Retrieval min_quality must be between 0.0 and 1.0")
        normalized = tuple(
            dict.fromkeys(value.strip() for value in self.doc_types if value.strip())
        )
        object.__setattr__(self, "doc_types", normalized)

    def cache_key(self) -> str:
        doc_types = ",".join(sorted(self.doc_types)) or "*"
        return (
            f"doc_types={doc_types};min_quality={self.min_quality:.4f};"
            f"include_inactive={int(self.include_inactive)}"
        )


class ChunkStore:
    def __init__(
        self,
        database_path: Path,
        embedding_dimensions: int,
        memory_limit: str,
        retrieval_candidate_multiplier: int | None = None,
        embedding_model: str | None = None,
        *,
        connection: duckdb.DuckDBPyConnection | None = None,
        rrf_min_score: float = 0.0,
    ) -> None:
        if connection is None:
            database_path.parent.mkdir(parents=True, exist_ok=True)
            if database_path.exists() and database_path.is_dir():
                raise ValueError(
                    f"Database path is a directory, not a DuckDB file: {database_path}. "
                    "Remove the directory and create an empty file or named volume."
                )
            self._connection = duckdb.connect(str(database_path))
            self._owns_connection = True
        else:
            self._connection = connection
            self._owns_connection = False
        self._embedding_dimensions = embedding_dimensions
        if rrf_min_score < 0:
            raise ValueError("rrf_min_score must be non-negative")
        self._rrf_min_score = rrf_min_score
        self._retrieval_candidate_multiplier = retrieval_candidate_multiplier or 1
        if self._retrieval_candidate_multiplier < 1:
            raise ValueError("retrieval_candidate_multiplier must be positive")
        self._connection.execute("SET memory_limit = ?", [memory_limit])
        self._connection.execute("INSTALL vss;")
        self._connection.execute("LOAD vss;")
        self._connection.execute("INSTALL fts;")
        self._connection.execute("LOAD fts;")
        self._connection.execute("SET hnsw_enable_experimental_persistence = true;")
        self._connection.execute("CREATE SEQUENCE IF NOT EXISTS chunks_id_seq;")
        self._connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id BIGINT PRIMARY KEY DEFAULT nextval('chunks_id_seq'),
                source VARCHAR NOT NULL,
                content VARCHAR NOT NULL,
                embedding FLOAT[{embedding_dimensions}] NOT NULL
            );
            """
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_metadata (
                key VARCHAR PRIMARY KEY,
                value VARCHAR NOT NULL
            );
            """
        )
        self._create_extraction_tables()
        self._validate_or_record_metadata(embedding_dimensions, embedding_model)
        self._validate_or_record_quality_gate_version()
        self.create_vector_index()

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        """Expose the shared connection for narrowly scoped read-only audit queries."""
        return self._connection

    @property
    def embedding_dimensions(self) -> int:
        return self._embedding_dimensions

    def _create_extraction_tables(self) -> None:
        """Create the extraction bookkeeping tables.

        The primary key is ``(source, backend)`` rather than ``source`` alone.
        The same source document can be extracted by more than one backend, and
        the two produce different Markdown, so a single-column key would let
        one backend's buffer silently overwrite the other's.
        """
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS extracted_documents (
                source VARCHAR NOT NULL,
                backend VARCHAR NOT NULL,
                md_path VARCHAR NOT NULL,
                source_sha256 VARCHAR NOT NULL,
                source_mtime_ns BIGINT NOT NULL,
                md_sha256 VARCHAR NOT NULL,
                table_count INTEGER NOT NULL DEFAULT 0,
                extraction_ms INTEGER NOT NULL DEFAULT 0,
                extracted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (source, backend)
            );
            """
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS indexed_documents (
                source VARCHAR PRIMARY KEY,
                sha256_hash VARCHAR NOT NULL,
                mtime_ns BIGINT NOT NULL,
                file_size BIGINT NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                indexed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                backend VARCHAR,
                agent_profile VARCHAR,
                agent_rationale VARCHAR,
                ingestion_ms INTEGER NOT NULL DEFAULT 0,
                quality_reasons VARCHAR DEFAULT '',
                quality_score DOUBLE DEFAULT 1.0,
                is_active BOOLEAN DEFAULT TRUE,
                review_status VARCHAR DEFAULT 'APPROVED',
                doc_type VARCHAR DEFAULT 'general',
                freshness_date TIMESTAMP,
                content_sha256 VARCHAR
            );
            """
        )
        # A database created before these columns existed keeps working: the
        # additive columns are added in place.
        for column, ddl in (
            ("file_size", "BIGINT DEFAULT 0"),
            ("backend", "VARCHAR"),
            ("agent_profile", "VARCHAR"),
            ("agent_rationale", "VARCHAR"),
            ("ingestion_ms", "INTEGER DEFAULT 0"),
            ("quality_reasons", "VARCHAR DEFAULT ''"),
            ("quality_score", "DOUBLE DEFAULT 1.0"),
            ("is_active", "BOOLEAN DEFAULT TRUE"),
            ("review_status", "VARCHAR DEFAULT 'APPROVED'"),
            ("doc_type", "VARCHAR DEFAULT 'general'"),
            ("freshness_date", "TIMESTAMP"),
            ("content_sha256", "VARCHAR"),
        ):
            self._connection.execute(
                f"ALTER TABLE indexed_documents ADD COLUMN IF NOT EXISTS {column} {ddl}"
            )
        self._create_evaluation_tables()

    def _create_evaluation_tables(self) -> None:
        self._connection.execute("CREATE SEQUENCE IF NOT EXISTS evaluation_runs_id_seq;")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                id BIGINT PRIMARY KEY DEFAULT nextval('evaluation_runs_id_seq'),
                run_type VARCHAR NOT NULL,
                corpus_path VARCHAR,
                executed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                recall_at_k DOUBLE NOT NULL DEFAULT 0.0,
                reciprocal_rank DOUBLE NOT NULL DEFAULT 0.0,
                answer_term_rate DOUBLE NOT NULL DEFAULT 0.0,
                average_latency_seconds DOUBLE NOT NULL DEFAULT 0.0,
                p50_retrieval_ms DOUBLE NOT NULL DEFAULT 0.0,
                p95_retrieval_ms DOUBLE NOT NULL DEFAULT 0.0,
                peak_duckdb_mb DOUBLE NOT NULL DEFAULT 0.0,
                db_file_mb DOUBLE NOT NULL DEFAULT 0.0,
                config_json VARCHAR NOT NULL DEFAULT '{}',
                metrics_json VARCHAR NOT NULL DEFAULT '{}',
                report_json VARCHAR NOT NULL DEFAULT '{}'
            );
            """
        )

    def record_extraction(
        self,
        source: str,
        backend: str,
        md_path: str,
        source_sha256: str,
        source_mtime_ns: int,
        md_sha256: str,
        table_count: int,
        extraction_ms: int,
    ) -> None:
        """Record one extracted document, replacing any earlier record."""
        self._connection.execute(
            """
            INSERT INTO extracted_documents (
                source, backend, md_path, source_sha256, source_mtime_ns,
                md_sha256, table_count, extraction_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (source, backend) DO UPDATE SET
                md_path = excluded.md_path,
                source_sha256 = excluded.source_sha256,
                source_mtime_ns = excluded.source_mtime_ns,
                md_sha256 = excluded.md_sha256,
                table_count = excluded.table_count,
                extraction_ms = excluded.extraction_ms,
                extracted_at = now();
            """,
            [
                source,
                backend,
                md_path,
                source_sha256,
                source_mtime_ns,
                md_sha256,
                table_count,
                extraction_ms,
            ],
        )

    def get_extraction(self, source: str, backend: str) -> tuple | None:
        """Return the extraction record for ``source`` and ``backend``."""
        return self._connection.execute(
            """
            SELECT source, backend, md_path, source_sha256, source_mtime_ns,
                   md_sha256, table_count, extraction_ms
            FROM extracted_documents
            WHERE source = ? AND backend = ?
            """,
            [source, backend],
        ).fetchone()

    def delete_extraction(self, source: str, backend: str) -> None:
        """Remove the extraction record for ``source`` and ``backend``."""
        self._connection.execute(
            "DELETE FROM extracted_documents WHERE source = ? AND backend = ?",
            [source, backend],
        )

    def list_extractions(self, backend: str | None = None) -> list[tuple]:
        """Return every extraction record, optionally filtered by backend."""
        if backend is None:
            return self._connection.execute(
                """
                SELECT source, backend, md_path, source_sha256, source_mtime_ns,
                       md_sha256, table_count, extraction_ms
                FROM extracted_documents
                ORDER BY source, backend
                """
            ).fetchall()
        return self._connection.execute(
            """
            SELECT source, backend, md_path, source_sha256, source_mtime_ns,
                   md_sha256, table_count, extraction_ms
            FROM extracted_documents
            WHERE backend = ?
            ORDER BY source
            """,
            [backend],
        ).fetchall()

    def record_indexed_document(
        self,
        source: str,
        sha256_hash: str,
        mtime_ns: int,
        file_size: int,
        chunk_count: int,
        backend: str | None = None,
        agent_profile: str | None = None,
        agent_rationale: str | None = None,
        ingestion_ms: int = 0,
        quality_reasons: str = "",
        quality_score: float = 1.0,
        review_status: str = "APPROVED",
        doc_type: str = "general",
        freshness_date: object | None = None,
        content_sha256: str | None = None,
    ) -> None:
        """Record the indexed state of one document."""
        is_active = review_status == "APPROVED"
        self._connection.execute(
            """
            INSERT INTO indexed_documents (
                source, sha256_hash, mtime_ns, file_size, chunk_count, backend,
                agent_profile, agent_rationale, ingestion_ms, quality_reasons,
                quality_score, is_active, review_status, doc_type, freshness_date,
                content_sha256
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (source) DO UPDATE SET
                sha256_hash = excluded.sha256_hash,
                mtime_ns = excluded.mtime_ns,
                file_size = excluded.file_size,
                chunk_count = excluded.chunk_count,
                backend = excluded.backend,
                agent_profile = excluded.agent_profile,
                agent_rationale = excluded.agent_rationale,
                ingestion_ms = excluded.ingestion_ms,
                quality_reasons = excluded.quality_reasons,
                quality_score = excluded.quality_score,
                is_active = excluded.is_active,
                review_status = excluded.review_status,
                doc_type = excluded.doc_type,
                freshness_date = excluded.freshness_date,
                content_sha256 = excluded.content_sha256,
                indexed_at = now();
            """,
            [
                source,
                sha256_hash,
                mtime_ns,
                file_size,
                chunk_count,
                backend,
                agent_profile,
                agent_rationale,
                ingestion_ms,
                quality_reasons,
                quality_score,
                is_active,
                review_status,
                doc_type or "general",
                freshness_date,
                content_sha256,
            ],
        )

    def get_indexed_document(self, source: str) -> tuple | None:
        """Return the indexed-state record for ``source``."""
        return self._connection.execute(
            """
            SELECT source, sha256_hash, mtime_ns, file_size, chunk_count,
                   backend, agent_profile, agent_rationale, ingestion_ms,
                   quality_reasons, quality_score, is_active, review_status, indexed_at,
                   doc_type, freshness_date, content_sha256
            FROM indexed_documents
            WHERE source = ?
            """,
            [source],
        ).fetchone()

    def list_indexed_documents(self) -> list[tuple]:
        """Return document-level ingestion and quality state."""
        return self._connection.execute(
            """
            SELECT source, sha256_hash, mtime_ns, file_size, chunk_count,
                   backend, agent_profile, agent_rationale, ingestion_ms,
                   quality_reasons, quality_score, is_active, review_status, indexed_at,
                   doc_type, freshness_date, content_sha256
            FROM indexed_documents
            ORDER BY indexed_at DESC, source
            """
        ).fetchall()

    def list_document_types(self) -> list[str]:
        """Return bounded document-type choices used by retrieval controls."""
        rows = self._connection.execute(
            """
            SELECT DISTINCT doc_type
            FROM indexed_documents
            WHERE doc_type IS NOT NULL AND doc_type <> ''
            ORDER BY doc_type
            LIMIT 100
            """
        ).fetchall()
        return [str(row[0]) for row in rows]

    def delete_indexed_document(self, source: str) -> None:
        """Remove the indexed-state record for ``source``."""
        self._connection.execute("DELETE FROM indexed_documents WHERE source = ?", [source])

    def record_evaluation_run(
        self,
        report: dict[str, object],
        corpus_path: str | None = None,
    ) -> int:
        import json

        summary = report.get("summary")
        summary = summary if isinstance(summary, dict) else {}
        config = report.get("config")
        config = config if isinstance(config, dict) else {}

        run_type = str(report.get("command", "evaluation"))
        recall_at_k = float(report.get("single_recall_at_k", 0.0) or 0.0)
        reciprocal_rank = float(report.get("single_mrr", 0.0) or 0.0)
        answer_term_rate = float(report.get("single_answer_term_rate", 0.0) or 0.0)
        average_latency = float(report.get("single_average_latency_seconds", 0.0) or 0.0)

        if run_type == "evaluate-chat":
            comparison = report.get("comparison")
            comparison = comparison if isinstance(comparison, dict) else {}
            baseline = report.get("baseline")
            baseline = baseline if isinstance(baseline, dict) else {}
            baseline_metrics = baseline.get("metrics")
            baseline_metrics = baseline_metrics if isinstance(baseline_metrics, dict) else {}
            recall_at_k = float(baseline_metrics.get("recall_at_k", 0.0) or 0.0)
            reciprocal_rank = float(baseline_metrics.get("reciprocal_rank", 0.0) or 0.0)
            answer_term_rate = float(baseline_metrics.get("expected_answer_term_rate", 0.0) or 0.0)
            average_latency = float(baseline_metrics.get("average_latency_seconds", 0.0) or 0.0)
            del comparison

        metrics = {
            "recall_at_k": recall_at_k,
            "reciprocal_rank": reciprocal_rank,
            "answer_term_rate": answer_term_rate,
            "average_latency_seconds": average_latency,
            "p50_retrieval_ms": float(summary.get("p50_retrieval_ms", 0.0) or 0.0),
            "p95_retrieval_ms": float(summary.get("p95_retrieval_ms", 0.0) or 0.0),
            "peak_duckdb_mb": float(summary.get("peak_duckdb_mb", 0.0) or 0.0),
            "db_file_mb": float(summary.get("db_file_mb", 0.0) or 0.0),
        }

        row = self._connection.execute(
            """
            INSERT INTO evaluation_runs (
                run_type, corpus_path, recall_at_k, reciprocal_rank,
                answer_term_rate, average_latency_seconds, p50_retrieval_ms,
                p95_retrieval_ms, peak_duckdb_mb, db_file_mb, config_json,
                metrics_json, report_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id;
            """,
            [
                run_type,
                corpus_path,
                recall_at_k,
                reciprocal_rank,
                answer_term_rate,
                average_latency,
                float(summary.get("p50_retrieval_ms", 0.0) or 0.0),
                float(summary.get("p95_retrieval_ms", 0.0) or 0.0),
                float(summary.get("peak_duckdb_mb", 0.0) or 0.0),
                float(summary.get("db_file_mb", 0.0) or 0.0),
                json.dumps(config),
                json.dumps(metrics),
                json.dumps(report),
            ],
        ).fetchone()
        return int(row[0])

    def list_evaluation_runs(self, limit: int = 20) -> list[tuple]:
        return self._connection.execute(
            """
            SELECT id, run_type, corpus_path, executed_at, recall_at_k,
                   reciprocal_rank, answer_term_rate, average_latency_seconds,
                   p50_retrieval_ms, p95_retrieval_ms, peak_duckdb_mb,
                   db_file_mb, config_json, metrics_json, report_json
            FROM evaluation_runs
            ORDER BY executed_at DESC, id DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()

    def _validate_or_record_metadata(
        self,
        embedding_dimensions: int,
        embedding_model: str | None,
    ) -> None:
        dimensions_row = self._connection.execute(
            "SELECT value FROM rag_metadata WHERE key = 'embedding_dimensions'"
        ).fetchone()
        model_row = self._connection.execute(
            "SELECT value FROM rag_metadata WHERE key = 'embedding_model'"
        ).fetchone()

        if dimensions_row is not None:
            recorded_dimensions = int(dimensions_row[0])
            if recorded_dimensions != embedding_dimensions:
                self.close()
                raise ValueError(
                    "Existing DuckDB data uses "
                    f"{recorded_dimensions}-dimensional embeddings, but this run expects "
                    f"{embedding_dimensions}. Rebuild the database with an offline migration."
                )
        else:
            self._connection.execute(
                "INSERT INTO rag_metadata (key, value) VALUES ('embedding_dimensions', ?)",
                [str(embedding_dimensions)],
            )

        if embedding_model:
            if model_row is not None and model_row[0] != embedding_model:
                self.close()
                raise ValueError(
                    f"Existing DuckDB data was indexed by embedding model {model_row[0]!r}, "
                    f"but this run expects {embedding_model!r}. Rebuild the database "
                    "with an offline migration."
                )
            if model_row is None:
                self._connection.execute(
                    "INSERT INTO rag_metadata (key, value) VALUES ('embedding_model', ?)",
                    [embedding_model],
                )

    def _validate_or_record_quality_gate_version(self) -> None:
        version = "1"
        row = self._connection.execute(
            "SELECT value FROM rag_metadata WHERE key = 'quality_gate_version'"
        ).fetchone()
        if row is None:
            self._connection.execute(
                "INSERT INTO rag_metadata (key, value) VALUES ('quality_gate_version', ?)",
                [version],
            )
            return
        if str(row[0]) != version:
            self.close()
            raise ValueError(
                f"Existing DuckDB data uses quality gate version {row[0]!r}, "
                f"but this run expects {version!r}. Rebuild the database with "
                "`duckdb-knowledge-base rebuild --yes`."
            )

    def create_vector_index(self) -> None:
        self._connection.execute(
            """
            CREATE INDEX IF NOT EXISTS chunks_hnsw_idx
            ON chunks USING HNSW (embedding) WITH (metric = 'cosine');
            """
        )

    def drop_vector_index(self) -> None:
        self._connection.execute("DROP INDEX IF EXISTS chunks_hnsw_idx")

    def close(self) -> None:
        if self._owns_connection:
            self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def replace_source(self, source: str) -> Iterator[None]:
        self._connection.execute("BEGIN TRANSACTION;")
        try:
            self._connection.execute("DELETE FROM chunks WHERE source = ?", [source])
            yield
        except BaseException:
            self._connection.execute("ROLLBACK;")
            raise
        else:
            self._connection.execute("COMMIT;")

    def insert_chunks(self, rows: list[ChunkRow]) -> None:
        if not rows:
            return
        self._connection.executemany(
            "INSERT INTO chunks (source, content, embedding) VALUES (?, ?, ?)",
            rows,
        )

    def refresh_fts_index(self) -> None:
        self._connection.execute("PRAGMA create_fts_index('chunks', 'id', 'content', overwrite=1);")

    def reconcile_sources(self, retained_sources: set[str]) -> int:
        rows = self._connection.execute("SELECT DISTINCT source FROM chunks").fetchall()
        stale_sources = [str(row[0]) for row in rows if str(row[0]) not in retained_sources]
        metadata_rows = self._connection.execute("SELECT source FROM indexed_documents").fetchall()
        stale_sources = list(
            dict.fromkeys(
                [
                    *stale_sources,
                    *[str(row[0]) for row in metadata_rows if str(row[0]) not in retained_sources],
                ]
            )
        )
        if not stale_sources:
            return 0
        self._connection.execute("BEGIN TRANSACTION;")
        try:
            deleted = 0
            for source in stale_sources:
                before = self._connection.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source = ?", [source]
                ).fetchone()[0]
                self._connection.execute("DELETE FROM chunks WHERE source = ?", [source])
                self._connection.execute("DELETE FROM indexed_documents WHERE source = ?", [source])
                deleted += int(before)
        except BaseException:
            self._connection.execute("ROLLBACK;")
            raise
        else:
            self._connection.execute("COMMIT;")
        return deleted

    def replace_folder(
        self,
        replacements: list[tuple[str, list[tuple[str, list[float]]]]],
        retained_sources: set[str],
        document_metadata: dict[str, dict[str, object]] | None = None,
    ) -> int:
        """Replace a complete folder snapshot in one transaction."""
        rows = self._connection.execute("SELECT DISTINCT source FROM chunks").fetchall()
        stale_sources = [str(row[0]) for row in rows if str(row[0]) not in retained_sources]
        replacement_sources = [source for source, _chunks in replacements]
        metadata_rows = self._connection.execute("SELECT source FROM indexed_documents").fetchall()
        stale_metadata_sources = [
            str(row[0]) for row in metadata_rows if str(row[0]) not in retained_sources
        ]

        self._connection.execute("BEGIN TRANSACTION;")
        try:
            deleted = 0
            for source in dict.fromkeys([*stale_sources, *replacement_sources]):
                before = self._connection.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source = ?", [source]
                ).fetchone()[0]
                self._connection.execute("DELETE FROM chunks WHERE source = ?", [source])
                deleted += int(before)
            for source in stale_metadata_sources:
                self._connection.execute("DELETE FROM indexed_documents WHERE source = ?", [source])
            indexed = 0
            for source, chunks in replacements:
                if not chunks:
                    continue
                self._connection.executemany(
                    "INSERT INTO chunks (source, content, embedding) VALUES (?, ?, ?)",
                    [(source, content, embedding) for content, embedding in chunks],
                )
                indexed += len(chunks)
            for source, metadata in (document_metadata or {}).items():
                self._connection.execute(
                    """
                    INSERT INTO indexed_documents (
                        source, sha256_hash, mtime_ns, file_size, chunk_count,
                        backend, agent_profile, agent_rationale, ingestion_ms,
                        quality_reasons, quality_score, is_active, review_status,
                        doc_type, freshness_date, content_sha256
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (source) DO UPDATE SET
                        sha256_hash = excluded.sha256_hash,
                        mtime_ns = excluded.mtime_ns,
                        file_size = excluded.file_size,
                        chunk_count = excluded.chunk_count,
                        backend = excluded.backend,
                        agent_profile = excluded.agent_profile,
                        agent_rationale = excluded.agent_rationale,
                        ingestion_ms = excluded.ingestion_ms,
                        quality_reasons = excluded.quality_reasons,
                        quality_score = excluded.quality_score,
                        is_active = excluded.is_active,
                        review_status = excluded.review_status,
                        doc_type = excluded.doc_type,
                        freshness_date = excluded.freshness_date,
                        content_sha256 = excluded.content_sha256,
                        indexed_at = now();
                    """,
                    [
                        source,
                        metadata.get("sha256_hash", ""),
                        metadata.get("mtime_ns", 0),
                        metadata.get("file_size", 0),
                        metadata.get("chunk_count", 0),
                        metadata.get("backend"),
                        metadata.get("agent_profile"),
                        metadata.get("agent_rationale"),
                        metadata.get("ingestion_ms", 0),
                        metadata.get("quality_reasons", ""),
                        metadata.get("quality_score", 1.0),
                        metadata.get("is_active", True),
                        metadata.get("review_status", "APPROVED"),
                        metadata.get("doc_type", "general"),
                        metadata.get("freshness_date"),
                        metadata.get("content_sha256"),
                    ],
                )
        except BaseException:
            self._connection.execute("ROLLBACK;")
            raise
        else:
            self._connection.execute("COMMIT;")
        return indexed

    def stats(self) -> tuple[int, int]:
        chunk_count, source_count = self._connection.execute(
            "SELECT COUNT(*), COUNT(DISTINCT source) FROM chunks"
        ).fetchone()
        return int(chunk_count), int(source_count)

    def search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        filters: RetrievalFilter | None = None,
    ) -> list[SearchResult]:
        return [
            (result.source, result.content, result.score)
            for result in self.search_with_ids(query, query_embedding, top_k, filters)
        ]

    def search_with_ids(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        filters: RetrievalFilter | None = None,
    ) -> list[ChunkSearchResult]:
        if len(query_embedding) != self._embedding_dimensions:
            raise ValueError(f"Query embedding must have {self._embedding_dimensions} dimensions")
        count = self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if count == 0:
            raise RuntimeError(
                "No documents are indexed. Run `duckdb-knowledge-base ingest` first."
            )

        active_filters = filters or RetrievalFilter()
        doc_type_placeholders = ", ".join("?" for _ in active_filters.doc_types)
        doc_type_predicate = (
            f"AND d.doc_type IN ({doc_type_placeholders})" if doc_type_placeholders else ""
        )
        eligibility_sql = f"""
            d.source IS NULL OR (
                (? OR d.is_active = TRUE)
                AND (? OR d.review_status <> 'NEEDS_REVIEW')
                AND d.quality_score >= ?
                {doc_type_predicate}
            )
        """
        eligibility_parameters = [
            active_filters.include_inactive,
            active_filters.include_inactive,
            active_filters.min_quality,
            *active_filters.doc_types,
        ]

        rows = self._connection.execute(
            f"""
            WITH vector_scored AS (
                SELECT
                    c.id,
                    c.source,
                    c.content,
                    array_cosine_similarity(c.embedding, ?::FLOAT[{self._embedding_dimensions}])
                        AS vec_score,
                    array_cosine_distance(c.embedding, ?::FLOAT[{self._embedding_dimensions}])
                        AS vec_distance
                FROM chunks AS c
                LEFT JOIN indexed_documents AS d
                  ON d.source = c.source
                WHERE {eligibility_sql}
            ),
            vector_candidates AS (
                SELECT
                    id,
                    source,
                    content,
                    vec_score,
                    NULL::DOUBLE AS kw_score,
                    ROW_NUMBER() OVER (
                        ORDER BY vec_distance ASC
                    ) AS vec_rank,
                    NULL::BIGINT AS kw_rank
                FROM vector_scored
                LIMIT ?
            ),
            keyword_scored AS (
                SELECT
                    c.id,
                    c.source,
                    c.content,
                    fts_main_chunks.match_bm25(c.id, ?) AS kw_score
                FROM chunks AS c
                LEFT JOIN indexed_documents AS d
                  ON d.source = c.source
                WHERE {eligibility_sql}
            ),
            keyword_candidates AS (
                SELECT
                    id,
                    source,
                    content,
                    NULL::DOUBLE AS vec_score,
                    kw_score,
                    NULL::BIGINT AS vec_rank,
                    ROW_NUMBER() OVER (ORDER BY kw_score DESC) AS kw_rank
                FROM keyword_scored
                WHERE kw_score > 0
                LIMIT ?
            ),
            candidates AS (
                SELECT * FROM vector_candidates
                UNION ALL
                SELECT * FROM keyword_candidates
            ),
            deduplicated AS (
                SELECT
                    id,
                    source,
                    content,
                    MAX(vec_score) AS vec_score,
                    MAX(kw_score) AS kw_score,
                    MAX(vec_rank) AS vec_rank,
                    MAX(kw_rank) AS kw_rank
                FROM candidates
                GROUP BY id, source, content
            )
            SELECT
                id,
                source,
                content,
                COALESCE(1.0 / (60.0 + vec_rank), 0.0)
                    + COALESCE(1.0 / (60.0 + kw_rank), 0.0) AS score
            FROM deduplicated
            WHERE (
                COALESCE(1.0 / (60.0 + vec_rank), 0.0)
                + COALESCE(1.0 / (60.0 + kw_rank), 0.0)
            ) >= ?
            ORDER BY score DESC
            LIMIT ?;
            """,
            [
                query_embedding,
                query_embedding,
                *eligibility_parameters,
                top_k * self._retrieval_candidate_multiplier,
                query,
                *eligibility_parameters,
                top_k * self._retrieval_candidate_multiplier,
                self._rrf_min_score,
                top_k,
            ],
        ).fetchall()
        return [
            ChunkSearchResult(
                chunk_id=int(chunk_id),
                source=source,
                content=content,
                score=float(score),
            )
            for chunk_id, source, content, score in rows
        ]


class ChunkRetrieverAdapter:
    def __init__(self, store: ChunkStore) -> None:
        self._store = store

    def search_with_ids(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        filters: RetrievalFilter | None = None,
    ) -> list[ChunkSearchResult]:
        return self._store.search_with_ids(query, query_embedding, top_k, filters)


class ChunkWriterAdapter:
    def __init__(self, store: ChunkStore) -> None:
        self._store = store

    def replace_source(self, source: str):
        return self._store.replace_source(source)

    def insert_chunks(self, rows: list[ChunkRow]) -> None:
        self._store.insert_chunks(rows)

    def reconcile_sources(self, retained_sources: set[str]) -> int:
        return self._store.reconcile_sources(retained_sources)

    def drop_vector_index(self) -> None:
        self._store.drop_vector_index()

    def refresh_fts_index(self) -> None:
        self._store.refresh_fts_index()

    def create_vector_index(self) -> None:
        self._store.create_vector_index()

    def replace_folder(
        self,
        replacements: list[tuple[str, list[tuple[str, list[float]]]]],
        retained_sources: set[str],
        document_metadata: dict[str, dict[str, object]] | None = None,
    ) -> int:
        return self._store.replace_folder(
            replacements,
            retained_sources,
            document_metadata,
        )
