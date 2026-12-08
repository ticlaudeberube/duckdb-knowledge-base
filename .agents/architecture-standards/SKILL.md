---
name: architecture-standards
description: Apply SOLID principles, Lean software design, and clean module boundaries when designing, refactoring, or reviewing Python code in duckdb-knowledge-base.
---

# Architecture & Code Design Standards

Use these principles whenever creating new modules, refactoring pipelines, or reviewing pull requests.

## 1. SOLID Principles in Python
- **Single Responsibility (SRP)**: Keep document extraction (Docling / PyMuPDF + Apple Vision OCR), text chunking, Ollama embedding generation, DuckDB persistence, and Streamlit UI (`app.py`) in separate modules. `app.py` must only handle UI state and presentation.
- **Open/Closed (OCP)**: Add new document formats or OCR/extraction engines by implementing a new extractor class/strategy rather than adding `if/elif` chains inside core ingestion logic.
- **Liskov Substitution (LSP)**: Docker (`Docling`) and macOS (`PyMuPDF4LLM` + Vision OCR) extractors must satisfy the same extractor contract and return usable text/Markdown, but their text shapes are intentionally different. Downstream structure analysis must use the shared helpers rather than assume backend-identical headings or tables.
- **Interface Segregation (ISP)**: Define small, focused `typing.Protocol` interfaces (e.g., `DocumentExtractor`, `EmbeddingProvider`, `VectorStore`) instead of monolithic service classes.
- **Dependency Inversion (DIP)**: High-level RAG orchestration (ingest and query workflows) must depend on abstractions (`Protocol` interfaces), injecting concrete Ollama and DuckDB implementations at the CLI/Streamlit entry points.

## 2. Lean & Pragmatic Engineering
- **YAGNI & Simplicity**: Build only what serves the current ingestion and hybrid-retrieval workflows. Avoid speculative abstractions, unused config flags, or unnecessary third-party libraries.
- **CPU & Memory First**: Respect local hardware constraints (`qwen2.5:3b`, `4096` context, `512` max output tokens, `4GB` default DuckDB memory). Stream or batch large document sets rather than loading entire corpora into memory.
- **Fail Fast & Explicitly**: Validate environment variables, model availability, and embedding dimensions (`768`) at startup before running expensive ingestion jobs.
- **Small, Testable Units**: Keep functions short and pure where possible so `pytest` suites can unit-test chunking, prefix formatting, and query fusion without requiring a live Ollama instance.
