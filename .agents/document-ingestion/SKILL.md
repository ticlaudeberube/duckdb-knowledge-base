---
name: document-ingestion
description: Implement, modify, or debug document extraction, OCR, file validation, and chunking across Docker (Docling) and macOS (PyMuPDF + Apple Vision OCR) in duckdb-knowledge-base.
---

# Document Ingestion & OCR Standards

Follow these rules whenever modifying file parsing, OCR backends, supported formats, or text chunking.

## 1. Platform Extractor Parity
- **Dual Backend Support**: Preserve both extraction paths:
  - **Docker / Linux**: Route PDFs and images through **Docling**.
  - **Direct macOS (`uv` runs)**: Route native text PDFs through **PyMuPDF** and scanned PDF pages / images through **Apple Vision OCR** to avoid heavy Docling dependencies on Intel Macs.
- **Unified Output Contract**: Both backends must output the same normalized structure (extracted text, source file path, page number, and metadata) so downstream chunking and indexing remain completely unaware of which backend ran.
- **Optional Import Isolation**: Guard macOS-only imports (`Vision`, `Quartz`, `pyobjc`) and Linux/Docker-only imports (`docling`) behind platform checks or lazy imports so `pytest` and CLI startup never crash on missing platform libraries.

## 2. File Handling & Idempotency
- **Supported Extensions**: Validate inputs strictly against `PDF`, `PNG`, `JPG/JPEG`, `TIF/TIFF`, and `WebP` (case-insensitive) before starting extraction.
- **Shared Storage Path**: Both CLI (`ingest`) and Streamlit uploads must read/write from `RAG_INGEST_DIR` (default `./data/ingestion`) without duplicating or corrupting existing files.
- **Idempotent Re-Ingestion**: Track file content hashes (e.g., SHA-256) or modification metadata so re-running `ingest` skips unchanged documents and cleanly replaces stale chunks when a file is updated.

## 3. Chunking Discipline
- **Context-Aware Sizing**: Size text chunks to fit comfortably within `nomic-embed-text` limits and allow multiple retrieved chunks inside `OLLAMA_NUM_CTX=4096` without truncating prompts.
- **Preserve Provenance**: Attach source filename, page number, and chunk index to every chunk so answers and Streamlit citations trace back to the exact source document.
