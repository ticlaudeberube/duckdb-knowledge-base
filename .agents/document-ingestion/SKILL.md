---
name: document-ingestion
description: Implement, modify, or debug document extraction, OCR, file validation, and chunking across Docker (Docling) and macOS (PyMuPDF + Apple Vision OCR) in duckdb-knowledge-base.
---

# Document Ingestion & OCR Standards

Follow these rules whenever modifying file parsing, OCR backends, supported formats, or text chunking.

## 1. Platform Extractor Parity
- **Two Backends, Two Text Shapes**: The backend is chosen by `RAG_EXTRACT_BACKEND`
  (`auto` | `docling` | `pymupdf`) and resolved in `extraction.py`:
  - **Docling**: rich Markdown with real `#` headings, pipe tables with separator
    rows, and fenced code blocks.
  - **PyMuPDF4LLM + Apple Vision OCR**: clean Markdown with inferred headings,
    lists, and tables (via `pymupdf4llm.to_markdown()`), page-delimited with
    `## Page N` markers. Runs on any CPU without heavy PyTorch/Docling
    dependencies. Rendered table rows are still frequently split into one column
    per line when `page_chunks` is not used.
  The two are **not** interchangeable. Any code that reasons about headings or
  tables must use the shared helpers in `chunking.py`
  (`count_content_headings()`, `count_table_lines()`,
  `parse_structural_blocks()`) rather than counting `#` or `|` characters.
- **Backend Resolution Is Strict on the Write Path**: `resolve_backend()` raises
  when an explicitly requested backend is unavailable. `resolve_backend_leniently()`
  downgrades, and is used only on read paths.
- **Fallback Is Per-Document**: `RoutedDocumentExtractor` prefers Docling when it
  is importable and falls back to the native PyMuPDF4LLM path on a per-file
  basis, so one bad document does not switch the backend for the whole corpus.
  **PyMuPDF4LLM is required for PDFs**: `pymupdf4llm.to_markdown()` is the only
  path used for PDF extraction. If it is unavailable or fails on a file, the
  extraction raises an error rather than falling back to raw PyMuPDF text
  (which produces no Markdown headings). Standalone images use Apple Vision OCR
  on the direct macOS path.
- **Optional Import Isolation**: Guard macOS-only imports (`ocrmac`) and
  Linux/Docker-only imports (`docling`) behind platform checks or lazy imports so
  `pytest` and CLI startup never crash on missing platform libraries. `pymupdf4llm`
  is imported lazily inside `PyMuPDF4LLMExtractor` so a missing package does not
  crash startup.
- **Current OCR Routing Gaps**: Treat scanned-PDF OCR and Docker PNG/JPG
  ingestion as unfinished. The normal PDF router uses PyMuPDF4LLM only and does
  not call Vision for an empty page; the non-PDF image router bypasses Docling,
  so image OCR is currently macOS-only.

## 2. File Handling & Idempotency
- **Supported Extensions**: `SUPPORTED_EXTENSIONS` in `ingestion.py` is the single
  source of truth: `.pdf`, `.png`, `.jpg`, `.txt`, `.md`, `.docx`. The Streamlit
  upload widget derives its accepted types from this set, so adding an extension
  here enables it everywhere. Case-insensitive matching is done via
  `path.suffix.lower()`; note that `.jpeg` is **not** currently accepted.
- **Shared Storage Path**: Both CLI (`ingest`) and Streamlit uploads read/write
  from `RAG_INGEST_DIR` (default `./data/ingestion`) without duplicating or
  corrupting existing files.
- **Two Distinct Idempotency Levels — Do Not Conflate Them**:
  - The **extraction stage** (`extract` / `ingest --full`) skips a source whose
    recorded `source_mtime_ns` still matches and whose buffer file still exists.
    The recorded `source_sha256` is stored for auditing but is **not** currently
    used for the skip decision.
  - The **indexing stage** (`ingest`) does **not** skip unchanged files: it
    re-extracts, re-chunks, and re-embeds every supported file on every run.
    Only the extraction stage is incremental today.

## 3. Chunking Discipline
- **Context-Aware Sizing**: Size text chunks to fit comfortably within
  `nomic-embed-text` limits and allow multiple retrieved chunks inside
  `OLLAMA_NUM_CTX=4096` without truncating prompts.
- **Provenance Today Is Coarse**: The `chunks` table stores only
  `(id, source, content, embedding)`. Page numbers survive only as the literal
  `## Page N` marker text inside `content`, and there is no per-chunk
  `chunk_index` or `section_header` column. Do not assume per-chunk metadata
  exists until the parent/child chunker lands (see `docs/plans/08-parent-child-contextual-chunking-plan.md`).
- **Do Not Assume Profile Geometry Is Applied**: The profiling agent computes
  `parent_size` / `child_size` / `child_overlap` per document and the result is
  recorded on `indexed_documents`, but `ingest_folder()` currently chunks with
  the flat `settings.chunk_size` / `settings.chunk_overlap` window. Treat the
  profile as recorded metadata, not as an active input to chunking.

## 4. Upstream Quality Gate
- `RAG_QUALITY_GATE_ENABLED` (default `false`) scores each document before it is
  chunked or embedded. A quarantined document is recorded with
  `review_status = 'NEEDS_REVIEW'`, contributes no chunks, and is removed from
  the folder snapshot so its stale chunks cannot be retrieved.
- The gate counts **corruption** (replacement characters, control characters,
  recognised mojibake), never raw non-ASCII ratio: the PDF backends legitimately
  emit box-drawing characters for rendered table borders.
- The gate is pure text analysis — no model call, no network — so the same input
  always produces the same score and it is usable as a CI gate.
