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
        self._validate_or_record_metadata(embedding_dimensions, embedding_model)
        self.create_vector_index()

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
    ) -> int:
        """Replace a complete folder snapshot in one transaction."""
        rows = self._connection.execute("SELECT DISTINCT source FROM chunks").fetchall()
        stale_sources = [str(row[0]) for row in rows if str(row[0]) not in retained_sources]
        replacement_sources = [source for source, _chunks in replacements]

        self._connection.execute("BEGIN TRANSACTION;")
        try:
            deleted = 0
            for source in dict.fromkeys([*stale_sources, *replacement_sources]):
                before = self._connection.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source = ?", [source]
                ).fetchone()[0]
                self._connection.execute("DELETE FROM chunks WHERE source = ?", [source])
                deleted += int(before)
            indexed = 0
            for source, chunks in replacements:
                if not chunks:
                    continue
                self._connection.executemany(
                    "INSERT INTO chunks (source, content, embedding) VALUES (?, ?, ?)",
                    [(source, content, embedding) for content, embedding in chunks],
                )
                indexed += len(chunks)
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

    def search(self, query: str, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        return [
            (result.source, result.content, result.score)
            for result in self.search_with_ids(query, query_embedding, top_k)
        ]

    def search_with_ids(
        self, query: str, query_embedding: list[float], top_k: int
    ) -> list[ChunkSearchResult]:
        if len(query_embedding) != self._embedding_dimensions:
            raise ValueError(f"Query embedding must have {self._embedding_dimensions} dimensions")
        count = self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if count == 0:
            raise RuntimeError(
                "No documents are indexed. Run `duckdb-knowledge-base ingest` first."
            )

        rows = self._connection.execute(
            f"""
            WITH vector_candidates AS (
                SELECT
                    id,
                    source,
                    content,
                    array_cosine_similarity(embedding, ?::FLOAT[{self._embedding_dimensions}])
                        AS vec_score,
                    NULL::DOUBLE AS kw_score
                FROM chunks
                ORDER BY array_cosine_distance(
                    embedding, ?::FLOAT[{self._embedding_dimensions}]
                )
                LIMIT ?
            )
            , keyword_candidates AS (
                SELECT id, source, content, NULL::DOUBLE AS vec_score, kw_score
                FROM (
                    SELECT
                        id,
                        source,
                        content,
                        fts_main_chunks.match_bm25(id, ?) AS kw_score
                    FROM chunks
                )
                WHERE kw_score > 0
                ORDER BY kw_score DESC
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
                    MAX(kw_score) AS kw_score
                FROM candidates
                GROUP BY id, source, content
            )
            SELECT
                id,
                source,
                content,
                ((COALESCE(vec_score, -1) + 1) / 2) * 0.7
                    + (COALESCE(kw_score, 0) / (COALESCE(kw_score, 0) + 1)) * 0.3 AS score
            FROM deduplicated
            ORDER BY score DESC
            LIMIT ?;
            """,
            [
                query_embedding,
                query_embedding,
                top_k * self._retrieval_candidate_multiplier,
                query,
                top_k * self._retrieval_candidate_multiplier,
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
        self, query: str, query_embedding: list[float], top_k: int
    ) -> list[ChunkSearchResult]:
        return self._store.search_with_ids(query, query_embedding, top_k)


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
    ) -> int:
        return self._store.replace_folder(replacements, retained_sources)
