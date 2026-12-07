# DuckDB Knowledge Base

Local RAG app using Python 3.11+ (`uv`), DuckDB (HNSW + FTS/BM25), Ollama (`nomic-embed-text`, `qwen2.5:3b`), and Streamlit.

## Commands
- Test: `uv run pytest`
- Lint & Format: `uv run ruff check . && uv run ruff format --check .`
- Run Web UI: `uv run streamlit run src/duckdb_knowledge_base/app.py`

## Git Workflow & Boundaries
- **NEVER run `git commit` or `git push`.** Leave all modified files unstaged/uncommitted in the working directory.
    - **Always end your response with a Commit Message Summary.** Provide a ready-to-copy commit message summarizing what
    changed and why, formatted as:
        - Subject line (imperative mood, max 50 characters)
        - Blank line
        - Bullet points explaining the key changes and rationale

## Skills & Conventions
Skills live in `.agents/<skill-name>/SKILL.md`:
- `python-standards`: Follow for Python 3.11+ typing, `uv`/`ruff` workflows, platform-guarded imports, and typed config handling.
- `architecture-standards`: Follow for SOLID, Lean, and module boundary rules.
- `duck-db-rag-storage`: Follow for DuckDB schemas, HNSW persistence, FTS/BM25, and connection lifecycles.
- `document-ingestion`: Follow for Docling vs. macOS Vision OCR parity, file validation, and chunking.
- `ingestion-pipeline`: Guides development, debugging, and maintenance of the end-to-end document ingestion pipeline for duckdb-knowledge-base .
- `docker-and-ollama-ops`: Follow for Docker/Compose and Ollama host resolution.
- `pytest-testing-standards`: Follow for offline `pytest` suites, `tmp_path` DuckDB tests, and deterministic fakes.
- Check `docs/` before introducing new dependencies or changing ingestion/retrieval pipelines.

## Plans
- Plans live in `docs/plans/` and are named `NN-<name>-plan.md` (for example `03-profiling-and-benchmarking-plan.md`).
- The number is the file's position in the documentation hierarchy, not the delivery order. Completed work keeps the lowest numbers; pending work follows in roadmap-phase order.
- When adding a plan, give it the next free number, link it from `docs/index.md` and `docs/roadmap.md`, and update any `plan NN` prose references.
