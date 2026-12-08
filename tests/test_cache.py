from pathlib import Path

from duckdb_knowledge_base.cache import DuckDBSemanticCache
from duckdb_knowledge_base.store import ChunkStore


def test_semantic_cache_reuses_similar_query(tmp_path: Path) -> None:
    with ChunkStore(
        tmp_path / "cache.duckdb",
        embedding_dimensions=3,
        memory_limit="1GB",
    ) as store:
        cache = DuckDBSemanticCache(
            store,
            similarity_threshold=0.99,
            max_entries=10,
        )
        version = cache.corpus_version()
        cache.store(
            query_text="first question",
            query_embedding=[1.0, 0.0, 0.0],
            corpus_version=version,
            model_name="chat-model",
            top_k=6,
            filter_key="none",
            answer_text="Cached answer",
            sources=["/docs/guide.pdf"],
            chunk_ids=[7],
        )

        cached = cache.lookup(
            query_text="equivalent question",
            query_embedding=[1.0, 0.001, 0.0],
            corpus_version=version,
            model_name="chat-model",
            top_k=6,
            filter_key="none",
        )

    assert cached is not None
    assert cached.text == "Cached answer"
    assert cached.chunk_ids == [7]


def test_semantic_cache_invalidates_after_corpus_change(tmp_path: Path) -> None:
    with ChunkStore(
        tmp_path / "cache-invalidation.duckdb",
        embedding_dimensions=3,
        memory_limit="1GB",
    ) as store:
        cache = DuckDBSemanticCache(
            store,
            similarity_threshold=0.9,
            max_entries=10,
        )
        old_version = cache.corpus_version()
        cache.store(
            query_text="question",
            query_embedding=[1.0, 0.0, 0.0],
            corpus_version=old_version,
            model_name="chat-model",
            top_k=3,
            filter_key="none",
            answer_text="Old answer",
            sources=[],
            chunk_ids=[],
        )
        store.record_indexed_document(
            source="/docs/updated.pdf",
            sha256_hash="new-hash",
            mtime_ns=1,
            file_size=1,
            chunk_count=0,
        )

        assert cache.corpus_version() != old_version
        assert (
            cache.lookup(
                query_text="question",
                query_embedding=[1.0, 0.0, 0.0],
                corpus_version=cache.corpus_version(),
                model_name="chat-model",
                top_k=3,
                filter_key="none",
            )
            is None
        )


def test_semantic_cache_clear_reports_deleted_entries(tmp_path: Path) -> None:
    with ChunkStore(
        tmp_path / "cache-clear.duckdb",
        embedding_dimensions=3,
        memory_limit="1GB",
    ) as store:
        cache = DuckDBSemanticCache(
            store,
            similarity_threshold=0.9,
            max_entries=10,
        )
        cache.store(
            query_text="question",
            query_embedding=[1.0, 0.0, 0.0],
            corpus_version=cache.corpus_version(),
            model_name="chat-model",
            top_k=3,
            filter_key="none",
            answer_text="answer",
            sources=[],
            chunk_ids=[],
        )

        assert cache.clear() == 1
