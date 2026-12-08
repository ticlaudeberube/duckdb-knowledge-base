---
name: ingestion-pipeline
description: Guides development, debugging, and maintenance of the end-to-end document ingestion pipeline for duckdb-knowledge-base (cross-platform parsing with Docling/PyMuPDF/ocrmac/python-docx, chunking, Ollama embeddings, and DuckDB storage). Use whenever modifying ingestion code, parsers, schemas, or CLI/Streamlit ingestion triggers.
---

# Ingestion Pipeline Skill (`duckdb-knowledge-base`)

## Architecture Overview
This project implements a local document RAG system with a strict cross-platform dependency split defined in `pyproject.toml`:
- **Package**: `duckdb_knowledge_base` (entry point: `duckdb_knowledge_base.cli:main`)
- **Python**: `>=3.11`
- **Core Stack**: `duckdb>=2.0.1`, `ollama>=0.6.5`, `pymupdf>=1.26,<2.0`, `python-docx>=1.2.0`, `streamlit>=1.45.0`
- **Platform Split**:
  - **Linux (`sys_platform == 'linux'`)**: Optional `docling>=2.156.0` with CPU-only PyTorch (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`).
  - **macOS (`sys_platform == 'darwin'`)**: Native `ocrmac>=1.0.1` + `pymupdf` (no Docling/PyTorch installed by default).

## Module Map — Know Which File Owns What
| Concern | Module |
| --- | --- |
| Backend resolution, buffer dirs, Markdown cleanup, hashes | `extraction.py` |
| Extractor classes, chunking/embedding orchestration, `ingest_folder` | `ingestion.py` |
| Character windows, structural block parsing, table splitting | `chunking.py` |
| DuckDB schema, transactions, hybrid search | `store.py` |
| Quality gate scoring | `quality.py` |
| Per-document chunk geometry profiling | `agent_profiler.py` |
| Settings / env parsing | `config.py` |

## Core Engineering Rules

### 1. Cross-Platform Parsing & Lazy Imports
- **Never** import `docling` or `torch` at the top level of shared modules; this will raise `ImportError` on macOS or Linux environments installed without `--extra docling`.
- **Never** import `ocrmac` unconditionally; guard it behind `sys.platform == "darwin"` or `try/except ImportError`.
- Route document extraction cleanly by file extension and platform availability:
  - `.pdf`: Use `docling` (`DocumentConverter`) when it is importable; otherwise
    use `pymupdf4llm.to_markdown()`. The normal PDF path currently does not use
    `ocrmac` for scanned pages.
  - `.docx`: Use `python-docx` (`docx.Document`).
  - Plain text / Markdown (`.txt`, `.md`): Read directly as UTF-8.
  - Standalone `.png` / `.jpg`: Use `ocrmac` on macOS. Docker currently routes
    them to native OCR instead of Docling, so this is a known gap.
- **Docling and PyMuPDF produce different text.** They are not interchangeable outputs. See `document-ingestion` for the structural rules that follow from this.

### 2. Docling Usage (`>=2.156.0`)
- Always configure Docling for CPU execution on Linux to match the `pytorch-cpu` index in `pyproject.toml` (avoid CUDA device assertions).
- Prefer structured Markdown export (`result.document.export_to_markdown()`) or structure-aware chunking (`HybridChunker`) so headings, lists, and tables retain context before embedding.
- Reuse a single `DocumentConverter` instance across batch runs rather than re-initializing models per file.

### 3. Chunking & Metadata Standards
- The `chunks` table currently stores exactly `(id, source, content, embedding)`. There is **no** `chunk_index`, `page_number`, or `section_header` column yet.
- Document-level state lives on `indexed_documents` (`sha256_hash`, `mtime_ns`, `file_size`, `chunk_count`, `backend`, `agent_profile`, `agent_rationale`, `quality_score`, `review_status`).
- Extraction bookkeeping lives on `extracted_documents`, keyed by `(source, backend)` so two backends cannot overwrite each other's buffer.
- **Do not add a `doc_id` column to `chunks`.** `chunks.source` (the absolute resolved path) is the stable key.

### 4. Ollama Embeddings (`>=0.6.5`)
- Use the official `ollama` Python client (`ollama.embed(...)` or `ollama.Client().embed(...)`) rather than legacy `/api/embeddings` endpoints.
- `OllamaDocumentEmbedder` is the **single** embedding adapter. It applies the Nomic task prefix, batches by `RAG_EMBEDDING_BATCH_SIZE`, and validates the returned count and dimensions at the boundary.
- Batch chunk texts where possible to reduce HTTP round-trips to the local Ollama daemon.
- Validate that the embedding vector dimension matches the target DuckDB column/index dimension before inserting.
- Handle connection errors (`ollama.ResponseError` or connection refused) gracefully with actionable messages reminding the user to verify the Ollama service and pulled embedding model.

### 5. DuckDB Storage & Vector Search (`>=2.0.1`)
- Keep schema initialization idempotent (`CREATE TABLE IF NOT EXISTS ...`).
- Wrap multi-chunk document inserts/updates in explicit transactions (`BEGIN TRANSACTION` ... `COMMIT`) so failed files do not leave partial documents in the knowledge base.
- When updating an existing document (matched by `source_path` with a changed `file_hash`), delete stale chunks for that `source_path` inside the same transaction before inserting new chunks.
- Use parameterized SQL queries (`?`) for all text and metadata inserts—never string-format document text into SQL statements.
- `ChunkStore.replace_folder()` is the folder-snapshot write: it deletes stale and replaced sources and inserts the new snapshot in **one** transaction.
- `store.drop_vector_index()` / `refresh_fts_index()` / `create_vector_index()` bracket every ingest so the HNSW and FTS indexes stay in sync with the chunk table.

### 6. Failure Isolation (an explicit design rule, not an accident)
- A document that fails extraction is **logged and skipped**; its existing chunks are **retained**, and it is excluded from the retained-source set so it is not treated as current.
- An empty document and a quality-gate quarantine both remove that source's stale chunks — a quarantined document must never remain retrievable.
- The HNSW/FTS index rebuild happens in a `finally` block so an aborted ingest still leaves the indexes consistent.

## Code Quality & Testing Conventions
- **Linter/Formatter**: Follow `ruff` rules configured in `pyproject.toml` (`line-length = 100`).
- **Testing**: Place unit and integration tests under `tests/` (`pytest>=9.2.0`). Mock `ollama` and heavy `docling` model downloads in unit tests so CI runs fast on both Linux and macOS.
- **UI/CLI Parity**: Keep core ingestion logic decoupled from `streamlit` (`streamlit>=1.45.0`) so both `duckdb_knowledge_base.cli:main` and the Streamlit UI invoke the exact same ingestion functions.

## Known Gaps — Do Not Assume These Work
These are **not** implemented yet. If a task depends on one, treat it as new work rather than assuming it exists:
- **Indexing is not incremental.** `ingest` re-extracts, re-chunks, and re-embeds every file on every run. Only the *extraction* stage skips unchanged sources (by `mtime_ns`). See `docs/plans/05-incremental-sha256-ingestion-plan.md`.
- **`ingest --full` does not imply buffer indexing.** The second stage reads buffers only when `RAG_MARKDOWN_BUFFER_ENABLED=true`.
- **Profile geometry is not applied to chunking.** The profiler's `parent_size` / `child_size` / `child_overlap` are recorded as metadata but chunking still uses the flat `settings.chunk_size` / `settings.chunk_overlap` window.
- **No per-chunk provenance.** No `chunk_index`, `page_number`, or `section_header` column exists.
- **No `status` CLI command** and no `Added / Updated / Skipped / Deleted` summary; `ingest` prints only the chunk count.
- **No parent/child chunking.** The `chunks` table is flat.
- **Quarantine is not surfaced as an audit view** yet, `is_active` is not set false by quarantine, and `is_active` is not consulted by retrieval.
- **Scanned-PDF OCR and Docker image ingestion are routing gaps.** Vision currently handles standalone macOS images only; Docker images bypass Docling.

## Checklist When Modifying Ingestion Code
1. Are platform-specific imports (`docling`, `ocrmac`) safely guarded?
2. Does the change preserve the distinction between the *extraction* stage (incremental) and the *indexing* stage (not yet incremental)?
3. Are DuckDB writes atomic per document and safe against SQL injection/quoting issues?
4. Does the change keep the HNSW and FTS indexes in sync with the chunk table?
5. Do all modified files pass `ruff check` (max line length 100) and `pytest`?
