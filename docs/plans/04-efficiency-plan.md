# Implementation Plan: DuckDB Knowledge Base Efficiency Upgrades

> **Execution Rules:** Follow `.agents/architecture-standards/SKILL.md`, `.agents/duck-db-rag-storage/SKILL.md`, `.agents/document-ingestion/SKILL.md`, `.agents/pytest-testing-standards/SKILL.md`, and `.agents/docker-and-ollama-ops/SKILL.md` across every phase.
> **Verification Gate (Run after every phase):** `uv run pytest && uv run ruff check . && uv run ruff format --check .`

---

## Current Status Snapshot

- **Already implemented:** batched document embedding, Nomic task prefixes, staged source replacement, source reconciliation, shared DuckDB connections, hybrid vector/BM25 retrieval, character-budgeted prompts, and `ChunkStore.stats()`.
- **Still needed:** true incremental ingestion metadata and skipped reprocessing, RRF plus a measurable relevance threshold, answer streaming, and CLI diagnostics.
- **Planning rule:** Do not rebuild or rename APIs that already exist. Rename configuration only when adding backward-compatible aliases is necessary.

## Phase 1: SHA-256 Incremental Ingestion & Pruning
**Goal:** Eliminate redundant OCR (Docling / Apple Vision) and embedding calls for unchanged files.

- [ ] **1.1 Schema & Metadata Store (`duck-db-rag-storage`)**
  - Add an internal `indexed_documents` table (`source VARCHAR PRIMARY KEY`, `sha256_hash VARCHAR NOT NULL`, `mtime_ns BIGINT NOT NULL`, `chunk_count INTEGER NOT NULL`, `indexed_at TIMESTAMP NOT NULL`) in `rag.duckdb`. Create it in `ChunkStore.__init__` in `src/duckdb_knowledge_base/store.py`, alongside the existing `chunks` and `rag_metadata` tables.
  - Use the existing absolute `source` convention as the stable chunk/document key; do not add a duplicate foreign-key schema without a migration need. The `chunks` table has no `doc_id` column and should not gain one.
  - Update the table and chunks atomically when replacing or deleting a source. Retain failed-source chunks and mark only successful, extracted sources as indexed.
  - Note that `ChunkStore.__init__` currently creates tables and indexes with `IF NOT EXISTS`, so adding `indexed_documents` is backward compatible with existing databases.
- [ ] **1.2 File Hashing & Diff Engine (`document-ingestion`, `architecture-standards`)**
  - Compute SHA-256 only for supported candidate files before extraction.
  - Reuse the existing staged full-folder replacement path, but classify each source as `unchanged`, `new`, `modified`, or `deleted`.
  - Skip extraction and embedding entirely for unchanged sources. Recheck the hash after extraction/replacement only if concurrent file changes must be detected safely.
- [ ] **1.3 Conditional FTS Rebuild**
  - Drop/recreate HNSW and rebuild FTS only when at least one source is changed or deleted.
  - Preserve the existing behavior for failed extractions: a failed source is retained and does not contribute to the rebuild changed-set.
- [ ] **1.4 Offline Tests (`pytest-testing-standards`)**
  - Add `tmp_path` tests for first ingest, unchanged second ingest, one modified file, one deleted file, failed extraction retention, and concurrent hash-change protection.
  - Assert unchanged runs perform `0` extractor and embedding calls and make no HNSW/FTS rebuild calls.
- [ ] **1.5 Markdown Extraction Buffer (`document-ingestion`)**
  - Add the reviewable Markdown extraction stage and the per-document chunk
    geometry from [plan 14](./14-markdown-buffer-profiler-audit-plan.md).
  - Reuse this phase's NEW/MODIFIED/DELETED classification and skip rule for
    the buffer rather than adding a second incremental path.
  - Keep the buffer, the profiling agent, and the parent/child topology behind
    the Phase 1 measurement gates; the flat splitter stays the default until
    the upgrade meets its budget.

---

## Phase 2: Harden Existing Batched Embeddings
**Status:** Implemented; close only remaining protocol and error-handling gaps.
**Goal:** Keep the existing batching efficient without duplicate Ollama calls or inconsistent provider behavior.

- [x] **2.1 Protocol & Client Update (`architecture-standards`)**
  - `DocumentEmbedder.embed_documents()` and `QueryEmbedder.embed_query()` already exist.
  - Nomic `search_document:` and `search_query:` prefixes are already applied by `format_embedding_input()`.
- [x] **2.2 Configurable Batching**
  - `RAG_EMBEDDING_BATCH_SIZE` already defaults to `64` and batches Ollama `/api/embed` calls.
  - Existing adapters validate returned counts and `EMBEDDING_DIMENSIONS`.
- [ ] **2.3 Remove Duplicate Embedding Paths**
  - Consolidate ingestion onto `DocumentEmbedder.embed_documents()` instead of retaining fallback loops in `ingestion.py`.
  - `ingestion.py` currently has **two** inline batching loops in `ingest_folder()` (one for the folder-replace path, one for the legacy path) plus `_embed_and_store_sources()`, which duplicates `OllamaDocumentEmbedder.embed_documents()` in the same module. Route all three through one adapter.
  - Preserve a single Ollama document adapter and normalize Ollama request errors at that boundary.
- [ ] **2.4 Offline Tests (`pytest-testing-standards`)**
  - Add fake-provider tests for empty input, exact batch boundaries, one-over boundaries, and provider output/count mismatch.

---

## Phase 3: Reciprocal Rank Fusion (RRF) & Context Token Budgeting
**Goal:** Replace ad hoc hybrid score normalization with deterministic RRF and enforce measured context limits.

- [ ] **3.1 Deterministic Hybrid Fusion (`duck-db-rag-storage`)**
  - Replace the weighted normalized score in `ChunkStore.search_with_ids()` with RRF: `score = 1 / (60 + rank_vec) + 1 / (60 + rank_bm25)`.
  - The current query computes `((COALESCE(vec_score, -1) + 1) / 2) * 0.7 + (COALESCE(kw_score, 0) / (COALESCE(kw_score, 0) + 1)) * 0.3`, where the vector branch is limited to `top_k * RAG_RETRIEVAL_CANDIDATE_MULTIPLIER` candidates and the keyword branch filters `kw_score > 0`.
  - Preserve results found by only one retrieval path and assign the missing rank a zero contribution.
  - Deduplicate chunks by stable chunk ID before scoring. The current query already deduplicates with `GROUP BY id, source, content`, so keep that and add rank assignment per branch.
  - Make the RRF constant configurable only if evaluation shows tuning is useful; default to `60`.
- [ ] **3.2 Relevance Threshold & Token Budget Cap**
  - Add `RAG_RRF_MIN_SCORE` and filter results after fusion, if the evaluation baseline supports an effective default.
  - Preserve the existing `RAG_PROMPT_MIN_CHARS` and `RAG_PROMPT_CHARS_PER_TOKEN` settings, but move context assembly and strict truncation into one RAG prompt-budget helper.
  - Account for system prefix, question, history, context, and `OLLAMA_NUM_PREDICT` so the prompt stays within `OLLAMA_NUM_CTX`.
- [ ] **3.3 Offline Tests (`pytest-testing-standards`)**
  - Add deterministic RRF ranking, deduplication, one-list-only, threshold, and tight-budget tests.
  - Run the live evaluation corpus before and after the change and keep the change only if recall/source grounding improves or does not regress.

---

## Phase 4: Streaming Responses in Streamlit (`app.py`)
**Goal:** Cut perceived chat latency in the web UI from seconds to instant token streaming.

- [ ] **4.1 Thin UI & Resource Caching (`architecture-standards`)**
  - Keep retrieval and answer orchestration in `RAGPipeline`; keep `app.py` focused on UI state and rendering.
  - Cache only stateless configuration/clients with `@st.cache_resource`; continue opening DuckDB connections per operation.
- [ ] **4.2 Token Streaming (`st.write_stream`)**
  - Add a narrow streaming answer protocol and `stream_answer(...) -> Iterator[str]` implementation using Ollama `stream=True`.
  - Expose `RAGPipeline.ask_stream(...) -> Iterator[str]` or a result object containing final sources; do not return sources before retrieval completes incorrectly.
  - Persist the complete streamed answer and source snapshot only after successful stream completion.
  - Render output with `st.write_stream(...)`, followed by expandable source citations.
- [ ] **4.3 Offline Tests (`pytest-testing-standards`)**
  - Unit-test chunk yielding, stream errors, empty/partial streams, and final source/citation formatting with fake providers.

---

## Phase 5: CLI `stats` & `doctor` Diagnostics
**Goal:** Provide instant visibility into index health, DB size, and Ollama readiness across local `uv` and Docker runs.

- [ ] **5.1 Diagnostics Command (`docker-and-ollama-ops`)**
  - Add `stats` and `doctor` subcommands to `build_parser()` in `src/duckdb_knowledge_base/cli.py`.
  - Add `OLLAMA_HOST_DOCKER` to `Settings` only for diagnostics/environment reporting. It is currently read only by `compose.yaml`; it is not a field on `Settings`.
  - Check `stats`: database size, distinct-source/document count, chunk count, HNSW index presence, and FTS readiness.
  - Check `doctor`: resolved host for direct/Docker context, Ollama reachability, configured embed/chat model presence, DuckDB readability, and basic retrieval prerequisites.
  - Open diagnostics read-only where supported; do not initialize or modify HNSW/FTS schemas during a read-only check. Note that `ChunkStore.__init__` currently runs `CREATE TABLE IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`, and `CREATE SEQUENCE IF NOT EXISTS`, so a read-only path needs a separate entry point that skips the `ChunkStore` constructor.
- [ ] **5.2 Documentation Sync**
  - Document `stats`, `doctor`, Docker/host behavior, and existing `RAG_EMBEDDING_BATCH_SIZE` in `README.md`, `.env.example`, and architecture docs.
