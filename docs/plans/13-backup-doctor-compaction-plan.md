# Implementation Plan: Safe Backup, Snapshot & HNSW Compaction CLI

> **Roadmap:** This plan contributes to
> [Roadmap Phase 10 (stream answers and add diagnostics)](../roadmap.md) and
> [Roadmap Phase 14 (polish and maintain)](../roadmap.md). Phase 10 already
> calls for read-only `stats` and `doctor` diagnostics; this plan specifies
> that command and adds the surrounding backup, restore, and compaction
> operations.

## 1. Objective
Add operational safety commands (`backup`, `restore`, `doctor`, and `compact`) to `duckdb-knowledge-base` to protect `./data/rag.duckdb` against experimental HNSW index persistence edge cases, accidental `rebuild` data loss, and fragmentation caused by incremental deletes.

---

## 2. Why This Matters in DuckDB RAG
* The README notes that **HNSW persistence is experimental in DuckDB** and recommends backing up `rag.duckdb` before running `rebuild --yes`.
* As `rag.duckdb` grows to hold chunks, FTS indexes, HNSW vector indexes, a `semantic_cache`, and (once plan 10 lands) `kg_entities`/`kg_relationships`, a single corrupted WAL file or interrupted write could wipe the entire knowledge base.
* Frequent incremental updates/deletes leave dead entries (tombstones) in HNSW and FTS indexes until rebuilt.

---

## 3. New CLI Commands (`src/duckdb_knowledge_base/cli.py`)

### A. `duckdb-knowledge-base backup`
Creates a consistent, atomic snapshot before destructive operations or on a schedule:
1. Flushes the Write-Ahead Log using `CHECKPOINT;`.
2. Copies `rag.duckdb` atomically (via temp file + `os.replace`) into `./data/backups/rag-YYYYMMDD-HHMMSS.duckdb`.
3. Writes a companion `.meta.json` recording schema version, embedding model, document count, chunk count, and SHA-256 checksum.
4. Prunes older snapshots beyond `RAG_BACKUP_RETENTION` (default `5`).

```bash
uv run duckdb-knowledge-base backup
# Output: Created backup ./data/backups/rag-20261206-123000.duckdb (14.2 MB, 42 docs, 618 chunks)
```

> **Note:** `rebuild --yes` already moves the existing database aside to
> `rag.duckdb.backup-<timestamp>` before removing it. The new `backup` command
> is the stronger guarantee: it checkpoints the WAL, verifies a checksum, and
> can run on a schedule. The two mechanisms should coexist, and `rebuild` should
> call `backup` before its own move so the snapshot is consistent.

### B. Auto-Backup Hook on `rebuild`
Update `duckdb-knowledge-base rebuild --yes` to automatically invoke `backup` before dropping tables unless `--no-backup` is explicitly passed.

### C. `duckdb-knowledge-base restore <backup-file>`
1. Verifies the backup file's SHA-256 checksum against `.meta.json`.
2. Backs up the current `rag.duckdb` to `rag-pre-restore.duckdb`.
3. Replaces `rag.duckdb` (removing any stale `.wal` file) and runs `doctor` to verify health.

### D. `duckdb-knowledge-base doctor`
Runs non-destructive integrity and consistency diagnostics across all tables and extensions:
* **Extension Check:** Verifies `vss`, `fts`, and (if enabled) `duckpgq` load cleanly.
* **WAL & File Health:** Checks for oversized `.wal` files and runs `PRAGMA integrity_check;`.
* **Embedding Dimension Parity:** Confirms all vectors in `chunks` match `EMBEDDING_DIMENSIONS` (`768`) and contain zero `NULL` or `NaN` vectors.
* **Source Consistency:** Reports chunk counts per `source` and flags sources whose chunks are missing from the FTS index.
* **Index Health:** Verifies HNSW and FTS indexes exist and execute a test similarity query without error.

> **Note:** There is no `documents` table and no `doc_id` column in the current
> schema. Chunk provenance is carried by the `source` column, and the
> `rag_metadata` table records `embedding_dimensions` and `embedding_model`.
> `doctor` must not assume a document table, and it must not introduce one.
> The graph tables (`kg_entities`, `kg_relationships`) only exist once
> [plan 10](./10-graphrag-implementation-plan.md) lands; check them only when
> they are present.
>
> **Operate on the active table set, not a fixed schema.** The checks above are
> written against the legacy `chunks` table. Once
> [plan 08](./08-parent-child-contextual-chunking-plan.md) lands, the indexed
> units are `child_chunks` joined to `parent_chunks`; once
> [plan 14](./14-markdown-buffer-profiler-audit-plan.md) lands, there is also
> an `extracted_documents` table. `doctor`, `stats`, and `compact` must
> discover which tables are present and check the units that are actually
> indexed, rather than assuming one fixed layout. The same read-only
> connection entry point must be shared with the audit view in
> [plan 14](./14-markdown-buffer-profiler-audit-plan.md), because
> `ChunkStore.__init__` runs `CREATE TABLE IF NOT EXISTS`,
> `CREATE INDEX IF NOT EXISTS`, and `CREATE SEQUENCE IF NOT EXISTS` and so
> cannot serve a read-only check.
>
> **Interaction with [plan 15](./15-metadata-contextual-quality-gate-plan.md).**
> Plan 15 adds a source eligibility filter and a quality gate that can leave a
> document indexed in the metadata but without chunks. `doctor` should report
> quarantined documents as a health signal rather than as an error, and
> `compact` must not drop the rows of a quarantined document — only its
> chunks. The vector-dimension parity check must inspect the units that are
> actually indexed, which after plan 08 are `child_chunks` rather than
> `chunks`.

### E. `duckdb-knowledge-base compact`
Reclaims disk space and eliminates HNSW/FTS delete tombstones:
1. Creates an automatic safety backup.
2. Drops and recreates the HNSW index (`DROP INDEX ...; CREATE INDEX ... USING HNSW ...`) and refreshes the DuckDB FTS index (`PRAGMA create_fts_index(..., overwrite=1)`).
3. Runs `CHECKPOINT;` and `VACUUM;` (or `COPY FROM DATABASE` into a fresh compacted file) and reports before/after file size in MB.

---

## 4. Configuration Additions (`.env.example`)
```env
RAG_BACKUP_DIR=data/backups
RAG_BACKUP_RETENTION=5
RAG_AUTO_BACKUP_ON_REBUILD=true
```

---

## 5. Module Structure (`src/duckdb_knowledge_base/maintenance.py`)
```python
from dataclasses import dataclass
from pathlib import Path
import hashlib
import shutil
import duckdb


@dataclass
class DoctorReport:
    ok: bool
    checks: list[dict[str, str]]  # [{"name": "hnsw_index", "status": "PASS", "detail": "..."}]


def create_backup(db_path: Path, backup_dir: Path, retention: int = 5) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.execute("CHECKPOINT;")
    # Atomic copy + SHA-256 metadata + retention pruning
    ...
```

---

## 6. Verification & Testing (`tests/test_maintenance.py`)
1. **Backup & Retention Test:** Run `create_backup` 7 times with `retention=5` and verify exactly 5 backup files + `.meta.json` sidecars remain.
2. **Checksum Mismatch Test:** Corrupt a backup file and verify `restore` refuses to overwrite the live database and reports the mismatch.
3. **Compaction Parity Test:** Ingest 10 files, delete 5, run `compact`, and assert `rag.duckdb` file size shrinks while search results for the remaining 5 files remain identical.

---

## 7. Implementation Milestones
1. **Milestone 1:** Implement `create_backup`, `restore_backup`, and retention pruning in `src/duckdb_knowledge_base/maintenance.py`, wired into `rebuild --yes`.
2. **Milestone 2:** Implement `run_doctor` checks (extensions, `NaN` vectors, FTS/HNSW index health, source consistency) and the CLI command.
3. **Milestone 3:** Implement `compact` index rebuild + file compaction CLI command and add `tests/test_maintenance.py`.
