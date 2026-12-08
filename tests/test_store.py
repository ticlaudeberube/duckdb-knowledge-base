from pathlib import Path

from duckdb_knowledge_base.store import (
    ChunkRetrieverAdapter,
    ChunkStore,
    ChunkWriterAdapter,
    RetrievalFilter,
)


def test_evaluation_runs_persist_and_list(tmp_path: Path) -> None:
    database_path = tmp_path / "evaluation-runs.duckdb"
    report = {
        "command": "evaluate-multi-hop",
        "single_recall_at_k": 0.9,
        "single_mrr": 0.8,
        "single_answer_term_rate": 0.7,
        "single_average_latency_seconds": 12.5,
        "summary": {
            "p50_retrieval_ms": 100.0,
            "p95_retrieval_ms": 200.0,
            "peak_duckdb_mb": 20.0,
            "db_file_mb": 30.0,
        },
        "config": {"embedding_model": "nomic-test"},
    }
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        run_id = store.record_evaluation_run(report, "docs/evaluations/test.json")
        runs = store.list_evaluation_runs()

    assert run_id > 0
    assert len(runs) == 1
    assert runs[0][1] == "evaluate-multi-hop"
    assert runs[0][4] == 0.9
    assert runs[0][5] == 0.8


def test_replace_folder_updates_chunks_and_metadata_atomically(tmp_path: Path) -> None:
    database_path = tmp_path / "atomic.duckdb"
    source = str((tmp_path / "document.txt").resolve())
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        indexed = store.replace_folder(
            [(source, [("Replacement", [1.0, 0.0, 0.0])])],
            {source},
            {
                source: {
                    "sha256_hash": "abc",
                    "mtime_ns": 10,
                    "file_size": 20,
                    "chunk_count": 1,
                    "backend": "pymupdf",
                    "agent_profile": "HIERARCHICAL",
                    "agent_rationale": "test",
                    "ingestion_ms": 5,
                    "quality_reasons": "",
                    "quality_score": 1.0,
                    "is_active": True,
                    "review_status": "APPROVED",
                }
            },
        )

        document = store.get_indexed_document(source)

    assert indexed == 1
    assert document is not None
    assert document[4] == 1
    assert document[11] == True


def test_hybrid_search_returns_vector_and_keyword_matches(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("vector.pdf"):
            store.insert_chunks([("vector.pdf", "A related passage", [0.0, 1.0, 0.0])])
        with store.replace_source("keyword.pdf"):
            store.insert_chunks([("keyword.pdf", "A rare keyword: quokka", [1.0, 0.0, 0.0])])
        store.refresh_fts_index()

    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        results = store.search("quokka", [0.0, 1.0, 0.0], top_k=2)

    assert {source for source, _content, _score in results} == {
        "vector.pdf",
        "keyword.pdf",
    }


def test_rrf_scores_chunks_from_both_candidate_lists(tmp_path: Path) -> None:
    database_path = tmp_path / "rrf.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("both.pdf"):
            store.insert_chunks([("both.pdf", "A rare keyword: quokka passage", [1.0, 0.0, 0.0])])
        store.refresh_fts_index()

        results = store.search_with_ids(
            "quokka",
            [1.0, 0.0, 0.0],
            top_k=1,
        )

    assert len(results) == 1
    assert results[0].source == "both.pdf"
    assert results[0].score > 0


def test_rrf_threshold_preserves_only_multi_list_evidence(tmp_path: Path) -> None:
    database_path = tmp_path / "rrf-threshold.duckdb"
    with ChunkStore(
        database_path,
        embedding_dimensions=3,
        memory_limit="1GB",
        rrf_min_score=0.02,
    ) as store:
        with store.replace_source("both.pdf"):
            store.insert_chunks([("both.pdf", "A rare keyword: quokka passage", [1.0, 0.0, 0.0])])
        store.refresh_fts_index()

        results = store.search_with_ids("quokka", [1.0, 0.0, 0.0], top_k=2)

    assert [result.source for result in results] == ["both.pdf"]


def test_search_applies_document_type_and_quality_filters(tmp_path: Path) -> None:
    database_path = tmp_path / "metadata-filter.duckdb"
    vector = [1.0, 0.0, 0.0]
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("guide.pdf"):
            store.insert_chunks([("guide.pdf", "Approved guide", vector)])
        with store.replace_source("notes.txt"):
            store.insert_chunks([("notes.txt", "Low quality notes", vector)])
        store.record_indexed_document(
            source="guide.pdf",
            sha256_hash="guide",
            mtime_ns=1,
            file_size=1,
            chunk_count=1,
            quality_score=0.95,
            doc_type="pdf",
        )
        store.record_indexed_document(
            source="notes.txt",
            sha256_hash="notes",
            mtime_ns=1,
            file_size=1,
            chunk_count=1,
            quality_score=0.4,
            doc_type="txt",
        )
        store.refresh_fts_index()

        results = store.search_with_ids(
            "guide",
            vector,
            top_k=5,
            filters=RetrievalFilter(doc_types=("pdf",), min_quality=0.8),
        )

    assert [result.source for result in results] == ["guide.pdf"]


def test_source_replacement_rolls_back_on_error(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("source.pdf"):
            store.insert_chunks([("source.pdf", "Original", [1.0, 0.0, 0.0])])

        try:
            with store.replace_source("source.pdf"):
                store.insert_chunks([("source.pdf", "Replacement", [0.0, 1.0, 0.0])])
                raise RuntimeError("force rollback")
        except RuntimeError as error:
            assert str(error) == "force rollback"

        store.refresh_fts_index()
        results = store.search("Original", [1.0, 0.0, 0.0], top_k=1)
        assert results[0][1] == "Original"


def test_768_dimension_embeddings_work_with_hnsw(tmp_path: Path) -> None:
    vector = [0.1] * 768
    with ChunkStore(
        tmp_path / "768-dimensions.duckdb",
        embedding_dimensions=768,
        memory_limit="1GB",
    ) as store:
        with store.replace_source("768.pdf"):
            store.insert_chunks([("768.pdf", "768 dimensional vector", vector)])
        store.refresh_fts_index()

        results = store.search("vector", vector, top_k=1)

    assert results[0][0] == "768.pdf"


def test_stats_reports_chunks_and_distinct_sources(tmp_path: Path) -> None:
    with ChunkStore(tmp_path / "stats.duckdb", embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("first.pdf"):
            store.insert_chunks(
                [
                    ("first.pdf", "First passage", [1.0, 0.0, 0.0]),
                    ("first.pdf", "Second passage", [0.0, 1.0, 0.0]),
                ]
            )
        with store.replace_source("second.pdf"):
            store.insert_chunks([("second.pdf", "Third passage", [0.0, 0.0, 1.0])])

        assert store.stats() == (3, 2)


def test_quarantined_document_is_inactive_and_excluded_from_search(tmp_path: Path) -> None:
    database_path = tmp_path / "quarantine.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("bad.pdf"):
            store.insert_chunks([("bad.pdf", "Corrupted content", [1.0, 0.0, 0.0])])
        store.record_indexed_document(
            source="bad.pdf",
            sha256_hash="bad",
            mtime_ns=1,
            file_size=10,
            chunk_count=1,
            quality_score=0.2,
            review_status="NEEDS_REVIEW",
        )
        store.refresh_fts_index()

        document = store.get_indexed_document("bad.pdf")
        assert document is not None
        assert document[11] == False

        results = store.search("Corrupted", [1.0, 0.0, 0.0], top_k=1)

    assert results == []


def test_reconcile_sources_removes_only_unretained_sources(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("kept.pdf"):
            store.insert_chunks([("kept.pdf", "Keep me", [1.0, 0.0, 0.0])])
        with store.replace_source("removed.pdf"):
            store.insert_chunks([("removed.pdf", "Remove me", [0.0, 1.0, 0.0])])

        deleted = store.reconcile_sources({"kept.pdf"})

        assert deleted == 1
        assert store.stats() == (1, 1)


def test_search_with_ids_exposes_chunk_provenance(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("source.pdf"):
            store.insert_chunks([("source.pdf", "Provenance passage", [1.0, 0.0, 0.0])])
        store.refresh_fts_index()

        results = store.search_with_ids("Provenance", [1.0, 0.0, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0].chunk_id > 0
    assert results[0].source == "source.pdf"


def test_chunk_store_adapters_expose_narrow_interfaces(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        writer = ChunkWriterAdapter(store)
        with writer.replace_source("adapter.pdf"):
            writer.insert_chunks([("adapter.pdf", "Adapter passage", [1.0, 0.0, 0.0])])
        writer.refresh_fts_index()

        retriever = ChunkRetrieverAdapter(store)
        results = retriever.search_with_ids(
            "Adapter",
            [1.0, 0.0, 0.0],
            top_k=1,
        )

        assert len(results) == 1
        assert results[0].source == "adapter.pdf"


def test_chunk_store_rejects_changed_embedding_dimensions(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ChunkStore(
        database_path,
        embedding_dimensions=3,
        memory_limit="1GB",
        embedding_model="nomic-a",
    ):
        pass

    try:
        ChunkStore(
            database_path,
            embedding_dimensions=4,
            memory_limit="1GB",
            embedding_model="nomic-a",
        )
    except ValueError as error:
        assert "3-dimensional" in str(error)
    else:
        raise AssertionError("Expected incompatible embedding dimensions to fail")


def test_chunk_store_rejects_changed_embedding_model(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ChunkStore(
        database_path,
        embedding_dimensions=3,
        memory_limit="1GB",
        embedding_model="nomic-a",
    ):
        pass

    try:
        ChunkStore(
            database_path,
            embedding_dimensions=3,
            memory_limit="1GB",
            embedding_model="nomic-b",
        )
    except ValueError as error:
        assert "nomic-a" in str(error)
        assert "nomic-b" in str(error)
    else:
        raise AssertionError("Expected incompatible embedding model to fail")


def test_chunk_store_rejects_directory_database_path(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    database_path.mkdir()

    try:
        ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB")
    except ValueError as error:
        assert "directory" in str(error)
    else:
        raise AssertionError("Expected a directory database path to fail")
