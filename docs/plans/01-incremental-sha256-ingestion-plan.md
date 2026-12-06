# Implementation Plan: Incremental SHA-256 Ingestion & Deletion Sync

**Target Repository:** `duckdb-knowledge-base`  
**Goal:** Eliminate redundant document parsing and Ollama embedding work by tracking file SHA-256 hashes in `rag.duckdb`, skipping unchanged files, updating modified files atomically, and purging deleted files.

---

## 1. Architecture & Design Principles
* **Single-Source State in DuckDB:** Track document ingestion metadata directly inside `rag.duckdb` so CLI (`ingest`) and Streamlit (`Index documents already in folder`) share identical state.
* **Fast-Path & Deep-Path Check:** Check file size and `mtime` first; compute SHA-256 only when metadata changes or on explicit `--verify-hashes`.
* **Cascade Cleanup:** Deleting or updating a document automatically purges its chunks, FTS entries, and optional Knowledge Graph edges (`kg_relationships`).

---

## 2. Database Schema (`src/duckdb_knowledge_base/db.py`)

```sql
CREATE TABLE IF NOT EXISTS documents (
    doc_id VARCHAR PRIMARY KEY,
    source_path VARCHAR UNIQUE NOT NULL,
    sha256_hash VARCHAR NOT NULL,
    file_size BIGINT NOT NULL,
    mtime_ns BIGINT NOT NULL,
    chunk_count INTEGER DEFAULT 0,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Ensure chunks table references doc_id for deterministic cleanup
-- ALTER TABLE chunks ADD COLUMN IF NOT EXISTS doc_id VARCHAR;
```

---

## 3. Ingestion Sync Algorithm (`src/duckdb_knowledge_base/ingest.py`)

### Step A: Scan & Classify Files
Walk `RAG_INGEST_DIR` for supported extensions (`.pdf`, `.docx`, `.md`, `.txt`, `.png`, `.jpg`) and classify each file into one of four states:
1. **`UNCHANGED`:** `source_path` exists in `documents` AND (`file_size`, `mtime_ns`) match (or `sha256_hash` matches). -> **Skip.**
2. **`NEW`:** `source_path` not in `documents`. -> **Parse, chunk, embed, insert.**
3. **`MODIFIED`:** `source_path` exists in `documents` AND `sha256_hash` differs. -> **Delete old chunks/edges, re-ingest, update `documents` row.**
4. **`DELETED`:** `source_path` exists in `documents` AND is missing on disk (unless `--keep-missing` flag is passed). -> **Purge chunks, edges, and `documents` row.**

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
* **HNSW Index:** DuckDB updates HNSW indexes incrementally on insert/delete; run `PRAGMA compact_hnsw_index(...)` or periodic `rebuild` only when `deleted_count` exceeds 20% of total chunks.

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

---

## 5. Verification Milestones
1. **Milestone 1:** Add `documents` table migration and SHA-256 helper.
2. **Milestone 2:** Implement `NEW / MODIFIED / UNCHANGED / DELETED` diffing and transactional chunk replacement.
3. **Milestone 3:** Add pytest suite covering file edit, file rename, file deletion, and interrupted-transaction rollback.
