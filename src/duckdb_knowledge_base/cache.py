import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from duckdb_knowledge_base.store import ChunkStore


@dataclass(frozen=True)
class CachedAnswer:
    text: str
    sources: list[str]
    chunk_ids: list[int] | None


class DuckDBSemanticCache:
    """Persist semantic answers on the pipeline's existing DuckDB connection."""

    def __init__(
        self,
        store: ChunkStore,
        *,
        similarity_threshold: float,
        max_entries: int,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._connection = store.connection
        self._dimensions = store.embedding_dimensions
        self._similarity_threshold = similarity_threshold
        self._max_entries = max_entries
        self._connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS semantic_cache (
                cache_id VARCHAR PRIMARY KEY,
                query_text VARCHAR NOT NULL,
                query_embedding FLOAT[{self._dimensions}] NOT NULL,
                answer_text VARCHAR NOT NULL,
                sources_json VARCHAR NOT NULL,
                chunk_ids_json VARCHAR,
                corpus_version VARCHAR NOT NULL,
                model_name VARCHAR NOT NULL,
                top_k INTEGER NOT NULL,
                filter_key VARCHAR NOT NULL,
                hit_count BIGINT NOT NULL DEFAULT 0,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_hit_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

    def corpus_version(self) -> str:
        rows = self._connection.execute(
            """
            SELECT source, sha256_hash, content_sha256, doc_type, quality_score,
                   is_active, review_status
            FROM indexed_documents
            ORDER BY source
            """
        ).fetchall()
        digest = hashlib.sha256()
        for row in rows:
            digest.update(json.dumps(row, default=str, separators=(",", ":")).encode("utf-8"))
        return digest.hexdigest()

    def lookup(
        self,
        *,
        query_text: str,
        query_embedding: list[float],
        corpus_version: str,
        model_name: str,
        top_k: int,
        filter_key: str,
    ) -> CachedAnswer | None:
        if len(query_embedding) != self._dimensions:
            raise ValueError(f"Query embedding must have {self._dimensions} dimensions")
        row = self._connection.execute(
            f"""
            SELECT cache_id, answer_text, sources_json, chunk_ids_json,
                   array_cosine_similarity(
                       query_embedding,
                       ?::FLOAT[{self._dimensions}]
                   ) AS similarity
            FROM semantic_cache
            WHERE corpus_version = ?
              AND model_name = ?
              AND top_k = ?
              AND filter_key = ?
            ORDER BY similarity DESC, last_hit_at DESC
            LIMIT 1
            """,
            [query_embedding, corpus_version, model_name, top_k, filter_key],
        ).fetchone()
        if row is None or float(row[4]) < self._similarity_threshold:
            return None
        self._connection.execute(
            """
            UPDATE semantic_cache
            SET hit_count = hit_count + 1, last_hit_at = CURRENT_TIMESTAMP
            WHERE cache_id = ?
            """,
            [row[0]],
        )
        sources = json.loads(str(row[2]))
        chunk_ids = json.loads(str(row[3])) if row[3] is not None else None
        return CachedAnswer(
            str(row[1]),
            [str(source) for source in sources],
            [int(chunk_id) for chunk_id in chunk_ids] if chunk_ids is not None else None,
        )

    def store(
        self,
        *,
        query_text: str,
        query_embedding: list[float],
        corpus_version: str,
        model_name: str,
        top_k: int,
        filter_key: str,
        answer_text: str,
        sources: Sequence[str],
        chunk_ids: Sequence[int] | None,
    ) -> None:
        if len(query_embedding) != self._dimensions:
            raise ValueError(f"Query embedding must have {self._dimensions} dimensions")
        self._connection.execute(
            """
            INSERT INTO semantic_cache (
                cache_id, query_text, query_embedding, answer_text, sources_json,
                chunk_ids_json, corpus_version, model_name, top_k, filter_key
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                str(uuid.uuid4()),
                query_text,
                query_embedding,
                answer_text,
                json.dumps(list(sources)),
                json.dumps(list(chunk_ids)) if chunk_ids is not None else None,
                corpus_version,
                model_name,
                top_k,
                filter_key,
            ],
        )
        self._connection.execute(
            """
            DELETE FROM semantic_cache
            WHERE cache_id NOT IN (
                SELECT cache_id
                FROM semantic_cache
                ORDER BY last_hit_at DESC, created_at DESC
                LIMIT ?
            )
            """,
            [self._max_entries],
        )

    def clear(self) -> int:
        deleted = int(self._connection.execute("SELECT COUNT(*) FROM semantic_cache").fetchone()[0])
        self._connection.execute("DELETE FROM semantic_cache")
        return deleted
