---
name: pytest-testing-standards
description: Write, organize, or debug unit and integration tests with pytest in duckdb-knowledge-base, including deterministic fakes for Ollama, DuckDB, and platform OCR.
---

# Testing & Mocking Standards (`pytest`)

Follow these rules whenever adding features, fixing bugs, or writing tests under `tests/`.

## 1. Fast, Offline-First Execution
- **Zero External Network/Daemon Calls**: Unit tests must run completely offline without a live Ollama server (`localhost:11434`) or downloaded Docling models.
- **Protocol-Based Fakes**: Inject lightweight fake/stub implementations matching your `EmbeddingProvider`, `ChatProvider`, and `DocumentExtractor` `Protocol` interfaces rather than monkeypatching deep internals.
- **Deterministic Embeddings**: In tests, return deterministic `768`-dimension `float` vectors (e.g., unit-normalized seeded vectors) so cosine HNSW similarity and hybrid ranking assertions are 100% reproducible.

## 2. DuckDB Test Isolation
- **Ephemeral Databases**: Use `tmp_path` (`tmp_path / "test_rag.duckdb"`) or `:memory:` per test function—never touch `./data/rag.duckdb` during test runs.
- **Verify Persistence & FTS**: Include dedicated tests that close and reopen a file-backed `tmp_path` DuckDB database to verify experimental HNSW index persistence and FTS/BM25 index recovery across restarts.

## 3. Cross-Platform & Edge-Case Coverage
- **Platform Matrix Safety**: Test macOS Vision OCR and Docling routing logic using mocked platform detectors (`sys.platform`) and stubbed extractors so the full test suite passes on both macOS and Linux CI.
- **Critical Edge Cases**: Always cover:
  - Empty, corrupted, or unsupported file types in `RAG_INGEST_DIR`.
  - `nomic-embed-text` task prefix verification (`search_document: ` vs. `search_query: `).
  - Embedding dimension mismatch detection (`EMBEDDING_DIMENSIONS != 768`).
- **Pre-Commit Gate**: Every change must pass `uv run pytest`, `uv run ruff check .`, and `uv run ruff format --check .`.
