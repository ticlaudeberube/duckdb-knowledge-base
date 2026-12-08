# Implementation Plan: Parent-Child & Contextual Header Chunking

> **Related:** [Plan 12 (structure-aware chunker)](./12-structure-aware-chunker-plan.md)
> defines how a single document is split at structural boundaries. That work
> supplies the section and block metadata this plan attaches to child chunks.

**Target Repository:** `duckdb-knowledge-base`  
**Goal:** Achieve fine-grained vector/BM25 retrieval accuracy using small child chunks (300 chars) while feeding rich surrounding context (1,500-char parent sections + document/heading headers) to `qwen2.5:3b`.

---

## 1. Architecture & Design Principles
* **Solve the Chunk-Size Trade-Off:** Small chunks (~300 chars) produce sharp, focused embeddings, while large chunks (~1,500 chars) give the LLM enough surrounding explanation to answer accurately. Separating **indexed units** from **context units** gives both benefits simultaneously.
* **Contextual Headers (Zero-LLM Overhead):** Prepend structural metadata (`Document: <filename> | Section: <heading>`) directly to each child chunk before embedding and BM25 indexing so pronouns ("it", "this module") resolve cleanly without requiring an LLM call per chunk.

---

## 2. Database Schema (`src/duckdb_knowledge_base/store.py`)

The schema is created in `ChunkStore.__init__` in
`src/duckdb_knowledge_base/store.py` (there is no `db.py` module in this
repository).

```sql
-- 1. Parent Chunks (LLM Context Units - ~1,500 chars)
CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    section_title VARCHAR,
    page_number INTEGER,
    parent_index INTEGER NOT NULL,
    content VARCHAR NOT NULL
);

-- 2. Child Chunks (Search & Embedding Units - ~300 chars)
CREATE TABLE IF NOT EXISTS child_chunks (
    child_id VARCHAR PRIMARY KEY,
    parent_id VARCHAR NOT NULL REFERENCES parent_chunks(parent_id),
    child_index INTEGER NOT NULL,
    contextual_text VARCHAR NOT NULL, -- Includes "Doc: ... | Section: ..." prefix
    embedding FLOAT[768] NOT NULL
);

CREATE INDEX IF NOT EXISTS child_chunks_hnsw_idx
ON child_chunks USING HNSW (embedding) WITH (metric = 'cosine');
```
*(Rebuild DuckDB FTS index over `child_chunks(child_id, contextual_text)`.)*

> **Schema note:** the existing `chunks` table uses `source` (the absolute
> resolved path) as its stable key, not `doc_id`/`source_path`. The SQL above
> follows that convention, as the original note in this section already
> required: the parent table carries `source`, and the child table inherits
> provenance through `parent_id` rather than repeating it. Do not silently
> introduce a second identifier scheme.
>
> `embedding FLOAT[768]` must match `EMBEDDING_DIMENSIONS`. The current
> `ChunkStore` takes the dimension as a constructor argument and validates it
> against `rag_metadata`, so the parent/child tables need the same treatment.
>
> [Plan 14](./14-markdown-buffer-profiler-audit-plan.md) supplies the
> per-document geometry for this schema and adds no columns to it.
> [Plan 15](./15-metadata-contextual-quality-gate-plan.md) adds governance
> columns to `parent_chunks` afterwards (`doc_type`, `quality_score`,
> `is_active`, and the contextual-summary cache); those are additive
> `ALTER TABLE` statements and do not change this plan's storage design.

---

## 3. Hierarchical Splitter Pipeline (`src/duckdb_knowledge_base/chunking.py`)

`chunking.py` currently exposes the flat `chunk_text(text, chunk_size,
overlap)` splitter plus structural parsing, heading/table detection, and
`split_markdown_table()` primitives from plan 12. Add `HierarchicalChunker`
alongside those primitives, keeping the flat function for comparison.

### Step A: Structure-Aware Parent Splitting
* For Markdown/DOCX/Docling output: split along section headings (`#`, `##`, `###`) first, then enforce `RAG_PARENT_CHUNK_SIZE=1500` with `200`-char overlap.
* Track `section_title` and `page_number` metadata on each `parent_chunk`.

### Step B: Child Splitting with Contextual Prefix
Split each `parent_chunk` into `RAG_CHILD_CHUNK_SIZE=300` chunks (`50`-char overlap) and format `contextual_text`:
```python
def format_contextual_child(filename: str, section: str | None, child_text: str) -> str:
    header = f"Document: {filename}"
    if section:
        header += f" | Section: {section}"
    return f"{header}\n{child_text}"
```

> **Optional context summary.** [Plan 15](./15-metadata-contextual-quality-gate-plan.md)
> extends this function with a fourth, optional `context_summary` parameter
> that defaults to `None` and prepends a one-sentence local summary. The
> parameter is optional precisely so this plan's call sites and tests keep
> working unchanged.

Embed the contextual text with `nomic-embed-text`. Do not hand-build the task
prefix: reuse `format_embedding_input(text, model, "document")` from
`src/duckdb_knowledge_base/embeddings.py`, which already applies
`search_document: ` for Nomic models.

---

## 4. Retrieval Deduplication (`src/duckdb_knowledge_base/store.py`)

There is no `retriever.py` module. Hybrid retrieval is
`ChunkStore.search_with_ids()` in `src/duckdb_knowledge_base/store.py`.

1. **Search on Children:** Run HNSW vector search + BM25 keyword search on `child_chunks` to retrieve top `RAG_TOP_K * 4` child matches.
2. **Map & Deduplicate to Parents:** Group matched `child_id`s by `parent_id`:
   * Score each `parent_id` by the highest child RRF score (plus a small bonus if multiple children from the same parent matched).
   * Select top `RAG_TOP_K` unique `parent_chunks` to place into the LLM prompt.
3. **Preserve Citations:** Pass `source`, `section_title`, and `page_number`
   into the final prompt citation formatter.

> `RAGPipeline.ask()` builds the prompt context inline and `Answer.sources`
> currently holds source paths while `Answer.chunk_ids` holds the selected
> chunk IDs. Extending citations with section/page metadata requires carrying
> those fields through `ChunkSearchResult` and the `AnswerGenerator` protocols.

---

## 5. Configuration & Migration

### `.env.example`
```env
RAG_CHUNKING_STRATEGY=parent_child   # options: flat | parent_child
RAG_PARENT_CHUNK_SIZE=1500
RAG_PARENT_CHUNK_OVERLAP=200
RAG_CHILD_CHUNK_SIZE=300
RAG_CHILD_CHUNK_OVERLAP=50
```

### Migration Note
Because changing chunking strategy alters schema and embeddings, trigger your existing `duckdb-knowledge-base rebuild --yes` safety check if `RAG_CHUNKING_STRATEGY` differs from stored database metadata.

---

## 6. Verification Milestones
1. **Milestone 1:** Implement `HierarchicalChunker` with heading detection and contextual header formatting.
2. **Milestone 2:** Add `parent_chunks` and `child_chunks` tables + parent deduplication in `store.py` (there is no `retriever.py` module; hybrid retrieval is `ChunkStore.search_with_ids()`).
3. **Milestone 3:** Compare `flat` vs `parent_child` retrieval recall using `evaluate-multi-hop`.

> **Geometry source.** The sizes in §5 are the defaults for an unprofiled
> document. [Plan 14](./14-markdown-buffer-profiler-audit-plan.md) may override
> them per document from its profiling agent; its `HIERARCHICAL` profile
> reproduces the values in §5 exactly, so an unprofiled document and a
> `HIERARCHICAL` document chunk identically.
>
> **Strategy default.** `RAG_CHUNKING_STRATEGY` stays `flat` until this plan's
> milestone 3 is measured against the Phase 1 baseline with `benchmark-diff`.
> The parent/child topology is a storage change and requires the offline
> rebuild described in §5.
