# Implementation Plan: Incremental SHA-256 Ingestion & Deletion Sync

**Target Repository:** `duckdb-knowledge-base`  
**Goal:** Eliminate redundant document parsing and Ollama embedding work by tracking file SHA-256 hashes in `rag.duckdb`, skipping unchanged files, updating modified files atomically, and purging deleted files.

## Current Status Snapshot

`indexed_documents`, `extracted_documents`, file hashing helpers,
NEW/MODIFIED/UNCHANGED/DELETED classification, `--force`, `--verify-hashes`,
`--keep-missing`, `status`, and Added/Updated/Skipped/Deleted summaries exist.
Chunk and metadata replacement now occurs in the same folder transaction;
concurrent source changes are detected and preserve existing chunks. A
2026-12-08 isolated copy of the real 16-document index completed an unchanged
ingest in 10.06 seconds with 0 added, 0 updated, 16 skipped, and no Ollama
parse/embed requests. That captures the fast path; a repeatable before/after
latency baseline for CI remains pending.

---

## 1. Architecture & Design Principles
* **Single-Source State in DuckDB:** Track document ingestion metadata directly inside `rag.duckdb` so CLI (`ingest`) and Streamlit (`Index documents already in folder`) share identical state.
* **Fast-Path & Deep-Path Check:** Check file size and `mtime` first; compute SHA-256 only when metadata changes or on explicit `--verify-hashes`.
* **Cascade Cleanup:** Deleting or updating a document automatically purges its chunks, FTS entries, and optional Knowledge Graph edges (`kg_relationships`).

---

## 2. Database Schema (`src/duckdb_knowledge_base/store.py`)

The schema lives in `ChunkStore.__init__` in
`src/duckdb_knowledge_base/store.py` (there is no `db.py` module in this
repository; `database.py` only owns the connection lifecycle). The existing
`chunks` table is:

```sql
CREATE TABLE IF NOT EXISTS chunks (
    id BIGINT PRIMARY KEY DEFAULT nextval('chunks_id_seq'),
    source VARCHAR NOT NULL,
    content VARCHAR NOT NULL,
    embedding FLOAT[768] NOT NULL
);
```

Add the document-metadata table next to it, in the same `ChunkStore`
constructor, and record it in `rag_metadata` alongside `embedding_dimensions`
and `embedding_model`:

```sql
CREATE TABLE IF NOT EXISTS indexed_documents (
    source VARCHAR PRIMARY KEY,
    sha256_hash VARCHAR NOT NULL,
    mtime_ns BIGINT NOT NULL,
    chunk_count INTEGER NOT NULL,
    indexed_at TIMESTAMP NOT NULL
);
```

> **Do not add a `doc_id` column to `chunks`.** The existing `chunks.source`
> column already holds the absolute resolved path and is the stable key used by
> `replace_source`, `replace_folder`, and `reconcile_sources`. Introducing a
> second identifier would duplicate state and require a migration.

---

## 3. Ingestion Sync Algorithm (`src/duckdb_knowledge_base/ingestion.py`)

The module is `ingestion.py`, not `ingest.py`. `ingest_folder()` is the entry
point and already classifies the folder against the current index through
`ChunkStore.replace_folder(replacements, retained_sources)`.

### Step A: Scan & Classify Files
Walk `RAG_INGEST_DIR` for supported extensions (`.pdf`, `.docx`, `.md`, `.txt`, `.png`, `.jpg`) and classify each file into one of four states:
1. **`UNCHANGED`:** `source_path` exists in `indexed_documents` AND (`file_size`, `mtime_ns`) match (or `sha256_hash` matches). -> **Skip.**
2. **`NEW`:** `source_path` not in `indexed_documents`. -> **Parse, chunk, embed, insert.**
3. **`MODIFIED`:** `source_path` exists in `indexed_documents` AND `sha256_hash` differs. -> **Delete old chunks/edges, re-ingest, update `indexed_documents` row.**
4. **`DELETED`:** `source_path` exists in `indexed_documents` AND is missing on disk (unless `--keep-missing` flag is passed). -> **Purge chunks, edges, and `indexed_documents` row.**

> `SUPPORTED_EXTENSIONS` in `ingestion.py` is the single source of truth for
> supported file types. Reuse it instead of restating the list, so the CLI,
> Streamlit uploader, and ingestion stay in sync.

### Step B: Transactional Per-Document Upsert
Wrap each document's ingestion in a DuckDB transaction (`BEGIN TRANSACTION; ... COMMIT;`) so an interrupted run (e.g., Ctrl+C or Ollama timeout) never leaves half-indexed documents marked as complete.

```python
import hashlib
from pathlib import Path


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()
```

### Step C: Index Maintenance
* **FTS Index:** Rebuild DuckDB FTS index once at the end of the `ingest` batch if `new_count + modified_count + deleted_count > 0`.
* **HNSW Index:** DuckDB updates HNSW indexes incrementally on insert/delete; run `PRAGMA hnsw_compact_index('chunks_hnsw_idx')` or periodic `rebuild` only when `deleted_count` exceeds 20% of total chunks.

> **Verified pragma name:** the HNSW compaction pragma is
> `hnsw_compact_index`, not `compact_hnsw_index`. The `vss` extension must be
> loaded first, which `ChunkStore.__init__` already does.

> **Extension by [plan 14](./14-markdown-buffer-profiler-audit-plan.md).** The
> table above keeps its five columns exactly as defined here. Plan 14 adds
> `agent_profile`, `agent_rationale`, and `ingestion_ms` as nullable columns
> through `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`, so this plan's DDL stays
> valid on its own and no migration is required for the additive columns.
>
> Plan 14 also introduces a `extracted_documents` table for its Markdown
> extraction buffer, and applies the same NEW/MODIFIED/DELETED classification
> to that buffer: an unchanged source is skipped, a modified buffer file is
> re-indexed on its own, and a deleted source purges its buffer file and row.
> The classification algorithm is reused, not replaced.
>
> **Extension by [plan 15](./15-metadata-contextual-quality-gate-plan.md).**
> Plan 15 adds governance columns (`doc_type`, `freshness_date`,
> `quality_score`, `is_active`, `review_status`) to this table through
> additive `ALTER TABLE` statements, so the five columns above stay valid on
> their own. A document quarantined by plan 15's quality gate still gets an
> `indexed_documents` row — with `is_active = FALSE` — so it remains part of
> this classification and can be restored after a manual edit.

---

## 4. Configuration & CLI Flags

### `.env.example`
```env
RAG_INCREMENTAL_INGEST=true
RAG_PRUNE_DELETED_FILES=true
```

### CLI Extensions
* `uv run duckdb-knowledge-base ingest` — Incremental by default; prints summary: `Added: 2 | Updated: 1 | Skipped: 14 | Deleted: 0`.
* `uv run duckdb-knowledge-base ingest --force` — Re-ingests all files regardless of hash.
* `uv run duckdb-knowledge-base status` — Lists indexed files, timestamps, and chunk counts.

> The `ingest` subcommand already exposes `--force`, but indexing remains
> unconditional today. Adding `--keep-missing` requires a new argument. `status`
> is still a new subcommand; `ChunkStore.stats()` already returns
> `(chunk_count, source_count)` and can back its summary line.

---

## 5. Verification Milestones
1. **Milestone 1:** Add the `indexed_documents` table in `ChunkStore` and the SHA-256 helper.
2. **Milestone 2:** Implement `NEW / MODIFIED / UNCHANGED / DELETED` diffing and transactional chunk replacement in `ingest_folder()`.
3. **Milestone 3:** Add pytest suite covering file edit, file rename, file deletion, and interrupted-transaction rollback.
