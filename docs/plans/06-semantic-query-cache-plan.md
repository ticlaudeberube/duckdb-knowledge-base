# Implementation Plan: DuckDB-Native Semantic Query Cache

**Target Repository:** `duckdb-knowledge-base`  
**Goal:** Return sub-second answers for repeated or semantically equivalent questions without invoking Ollama's chat model (`qwen2.5:3b`), while guaranteeing zero stale answers when documents are added or updated.

---

## Current Status Snapshot

Implemented behind `RAG_CACHE_ENABLED=false`. The cache uses the shared DuckDB
connection, semantic query vectors, a corpus fingerprint derived from indexed
content and eligibility state, LRU eviction, and configuration/filter isolation.
CLI and Streamlit bypass/clear controls are available. Activation remains gated
on latency and quality comparison against the corpus baseline.

On 2026-12-08, an isolated run against the real index reduced a repeated
question from 350.45 seconds (local embed + chat) to 2.19 seconds (embed +
cache lookup), with the chat request omitted on the second run. This is local
latency evidence, not a substitute for corpus-wide answer-quality evaluation.

## 1. Architecture & Design Principles
* **Reuse Existing Embeddings:** You already embed every user query via `nomic-embed-text` (`768` dims) for HNSW retrieval. Querying the cache costs `< 2ms` in DuckDB.
* **Corpus-Fingerprint Invalidation:** Tie every cached entry to a `corpus_version` hash derived from the `documents` table (`MAX(ingested_at)` + `COUNT(*)`). Any new or modified document automatically invalidates stale cache hits.
* **Scope Isolation:** Cache stateless `ask` queries and standalone rewritten chat queries (`RAG_REWRITE_ENABLED=true`), while skipping raw un-rewritten follow-up turns (`"What about the second one?"`) that depend on prior chat turns.

---

## 2. Database Schema (`src/duckdb_knowledge_base/store.py`)

The schema is created in `ChunkStore.__init__` in
`src/duckdb_knowledge_base/store.py` (there is no `db.py` module in this
repository). Add the cache table there, or in a dedicated `cache.py` store that
takes the shared connection:

```sql
CREATE TABLE IF NOT EXISTS semantic_cache (
    cache_id VARCHAR PRIMARY KEY,
    query_text VARCHAR NOT NULL,
    query_embedding FLOAT[768] NOT NULL,
    answer_text VARCHAR NOT NULL,
    sources_json VARCHAR NOT NULL,       -- Serialized list of chunk_ids & citations
    corpus_version VARCHAR NOT NULL,     -- Invalidates automatically on ingest/rebuild
    model_name VARCHAR NOT NULL,         -- Invalidates if OLLAMA_CHAT_MODEL changes
    top_k INTEGER NOT NULL,
    hit_count INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_hit_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS semantic_cache_hnsw_idx
ON semantic_cache USING HNSW (query_embedding) WITH (metric = 'cosine');
```

> The cache table needs the `vss` extension for its HNSW index. `ChunkStore`
> already loads `vss` and `fts` in its constructor, so share that connection
> instead of opening a second one (DuckDB allows only one writer per process).

---

## 3. Cache Lookup & Write Flow (`src/duckdb_knowledge_base/cache.py`)

### Step A: Compute `corpus_version`
Derive the version from index state that actually changes on ingest. The
current schema stores `embedding_dimensions` and `embedding_model` in
`rag_metadata`, but the `chunks` table has no timestamp column, so
`MAX(ingested_at)` over `chunks` is not expressible today. Use the
`indexed_documents` table from plan 05:

```python
def get_corpus_version(con) -> str:
    row = con.execute("""
        SELECT COALESCE(CAST(COUNT(*) AS VARCHAR), '0') || ':' ||
               COALESCE(CAST(MAX(indexed_at) AS VARCHAR), 'none')
        FROM indexed_documents
    """).fetchone()
    return row[0]
```

> **Dependency:** this requires plan 05 (`indexed_documents`) to land first, or
> an explicit `corpus_version` value stored in the existing `rag_metadata`
> table and updated on every successful ingest.
>
> **Interaction with
> [plan 14](./14-markdown-buffer-profiler-audit-plan.md).** Plan 14 keeps the
> `indexed_documents` table and its `indexed_at` column, and adds only
> nullable columns, so the `corpus_version` derivation above continues to
> work. A manual edit to a Markdown buffer file re-indexes that document and
> updates its `indexed_at`, which invalidates the cache automatically. If
> plan 14's buffer becomes the canonical corpus, `corpus_version` must be
> derived from the buffer state rather than from the source files.
>
> **Dependency on [plan 15](./15-metadata-contextual-quality-gate-plan.md).**
> Plan 15 adds a metadata filter to the retrieval call. A cached answer
> produced under one filter must not be served for a query with a different
> filter, so the cache key must include the filter, or the cache must be
> bypassed whenever a filter is active.

### Step B: Lookup Before LLM Generation
1. Embed incoming standalone query with `search_query: <query>`.
2. Query `semantic_cache` filtered by `corpus_version`, `model_name`, and `top_k`:
   ```sql
   SELECT cache_id, answer_text, sources_json,
          array_cosine_similarity(query_embedding, $q_emb::FLOAT[768]) AS sim
   FROM semantic_cache
   WHERE corpus_version = $corpus_version
     AND model_name = $model_name
     AND top_k = $top_k
   ORDER BY sim DESC
   LIMIT 1;
   ```
3. If `sim >= RAG_CACHE_SIMILARITY_THRESHOLD` (default `0.96`):
   * Increment `hit_count` and update `last_hit_at`.
   * Return cached answer immediately with metadata flag `cached=True`.

### Step C: Cache Eviction
Cap table size at `RAG_CACHE_MAX_ENTRIES` (default `500`) using LRU eviction (`DELETE FROM semantic_cache WHERE cache_id NOT IN (SELECT cache_id FROM semantic_cache ORDER BY last_hit_at DESC LIMIT 500)`).

---

## 4. Configuration & UI Integration

### `.env.example`
```env
RAG_CACHE_ENABLED=true
RAG_CACHE_SIMILARITY_THRESHOLD=0.96
RAG_CACHE_MAX_ENTRIES=500
```

### CLI & Streamlit UX
* **CLI:** Add `--no-cache` flag to `ask` and `uv run duckdb-knowledge-base cache clear` command.
* **Streamlit (`app.py`):** Display a subtle `"Cached response"` badge when a cache hit occurs, plus a `"Bypass cache"` toggle in the sidebar.

---

## 5. Verification Milestones
1. **Milestone 1:** Create `semantic_cache` DDL and `get_corpus_version()` helper.
2. **Milestone 2:** Integrate lookup/store hooks into the `ask` and `chat` pipelines.
3. **Milestone 3:** Test cache hit latency, threshold boundary (`0.95` vs `0.97`), and automatic invalidation after `ingest`.
