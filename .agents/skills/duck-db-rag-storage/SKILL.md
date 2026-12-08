---
name: duckdb-rag-storage
description: Implement, query, migrate, or debug DuckDB schemas, cosine HNSW vector indexes, FTS/BM25 keyword search, and connection lifecycle in duckdb-knowledge-base.
---

# DuckDB Hybrid RAG Storage Standards

Follow these rules whenever modifying database schemas, retrieval queries, or index management in `rag.duckdb`.

## 1. Connection & Persistence Lifecycle
- **Single Writer Discipline**: DuckDB enforces single-process write locks. Ensure CLI (`ingest`) and Streamlit (`app.py`) open connections with short, deterministic context managers (`with duckdb.connect(...)`) and close cleanly so locks are never leaked.
- **Experimental HNSW Persistence**: DuckDB's persistent HNSW index requires `SET hnsw_enable_experimental_persistence = true;` before creating or loading persistent cosine HNSW indexes. Always verify index recovery across process restarts.
- **Memory Ceiling**: Apply `SET memory_limit = '...'` from `DUCKDB_MEMORY_LIMIT` (default `4GB`) immediately upon opening a connection.

## 2. Schema & Embedding Integrity
- **Fixed Vector Dimensions**: Store embeddings in `FLOAT[768]` (matching `EMBEDDING_DIMENSIONS`). Never alter dimensions or `OLLAMA_EMBED_MODEL` (`nomic-embed-text`) against an existing `rag.duckdb` without triggering a full schema and index rebuild.
- **Nomic Task Prefixes**: Enforce `search_document: ` prefixes before inserting document chunks and `search_query: ` prefixes before running similarity queries.
- **Parameterized SQL**: Always use bound parameters (`?` or `$name`) for user queries, file paths, and metadata—never string interpolation.

## 3. Hybrid Retrieval (HNSW + FTS/BM25)
- **Dual Candidate Generation**: Combine cosine similarity candidates from the HNSW index (`array_cosine_distance`) with keyword candidates from DuckDB's `fts` extension (`match_bm25`).
- **Deterministic Fusion & Deduplication**: Deduplicate chunks by stable chunk ID before fusing scores (e.g., Reciprocal Rank Fusion) and enforce a strict top-K budget so assembled context fits well within `OLLAMA_NUM_CTX` (`4096`).
- **Index Synchronization**: Rebuild or update the FTS index after batch document ingestion so keyword search stays in sync with vector embeddings.
