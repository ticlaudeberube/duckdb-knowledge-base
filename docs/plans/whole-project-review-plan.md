# Whole-Project Review Plan

## Review scope

Review all application surfaces:

- Python domain modules;
- CLI;
- Streamlit UI;
- DuckDB schema and indexes;
- ingestion and OCR;
- chunking and embeddings;
- Ollama integration;
- Docker/Compose;
- configuration;
- tests;
- documentation.

## 1. Domain and SOLID review

Inspect package boundaries and responsibilities.

Check:

- whether `rag.py` becomes the coordination root;
- whether `store.py` combines unrelated storage concerns;
- whether CLI and UI duplicate domain behavior;
- whether settings parsing is strict and consistent;
- whether Ollama and DuckDB use narrow, injectable boundaries.

Report responsibilities and the smallest refactor sequence.

## 2. Retrieval correctness

Verify:

- vector and BM25 candidate sizes are balanced;
- normalized hybrid scores remain meaningful;
- duplicate and stale chunks are handled deliberately;
- FTS refresh timing is correct;
- source replacement is transactional;
- HNSW recreation is safe;
- dimension mismatch fails clearly;
- empty indexes return actionable errors.

- retrieval query and answer latency at the default memory limit

Use a fixed, reproducible evaluation corpus with:

- keyword-only queries;
- semantic-only queries;
- mixed queries;
- unrelated queries;
- at least three relevant chunks or sources per category, where applicable;
- explicit expected sources or chunk IDs for every relevant query.

Report Recall@6, MRR, and answer quality for the fixed corpus. Treat the following as
release gates:

- no relevant-query regression against the recorded baseline;
- at least 90% Recall@6 on the fixed relevant-query corpus;
- at least 80% MRR on the fixed relevant-query corpus;
- unrelated queries must not claim an answer is supported by retrieved context;
- no increase in average retrieval latency beyond 20% over the baseline.

Record the query corpus, score method, environment, model versions, database state,
and measured baseline in the review report.

## 3. Ingestion correctness

Review PDF, Docling, image OCR, and chunking behavior.

Verify:

- file discovery is deterministic;
- unsupported and empty files are handled;
- PDF page boundaries survive extraction;
- chunk boundaries retain sufficient context;
- OCR fallback is correct;
- embedding batches are consistent;
- source replacement cannot leave partial data;
- extraction failures are visible.

Investigate source paths, metadata, memory behavior, and index freshness.

Verify database integrity and write safety explicitly:

- deletion and insertion for a source are atomic;
- FTS refresh and vector-index refresh run only after the source transaction commits;
- failed extraction does not delete or replace existing chunks for that source;
- interrupted embedding or extraction leaves no partial source replacement;
- existing chunks remain readable after rollback;
- duplicate source paths do not create duplicate logical documents.

Run source replacement and interruption checks against a temporary database and keep
sample documents for any malformed-extraction reproduction.

## 4. API and data-model review

Review `ChunkStore`, `Settings`, `Answer`, CLI arguments, and Streamlit state.

Check:

- result completeness;
- argument validation;
- settings precedence;
- path handling in host and Docker modes;
- error types;
- backward compatibility;
- database migration behavior.

Treat database compatibility as a versioned migration concern. Define and verify:

- the current schema and index versions;
- startup behavior for databases missing chat, FTS, or HNSW structures;
- changing embedding dimensions with an existing database;
- missing or incompatible HNSW/FTS metadata;
- upgrade behavior and an explicit downgrade or rollback procedure;
- whether migration work is transactional or requires an offline rebuild.

## 5. Security and privacy

Review:

- upload filename and path traversal handling;
- document paths in logs and UI;
- SQL parameterization;
- Ollama host validation;
- environment and secret handling;
- source content sent to Ollama;
- Docker mount boundaries;
- persisted session privacy.

Ensure no `.env` or database file is committed.

## 6. Operational reliability

Verify:

- CLI and web use intended database paths;
- Ollama is reachable in Docker;
- bind mounts and volumes are correct;
- memory limits are valid;
- startup produces actionable errors;
- concurrent CLI/web access is avoided;
- interrupted ingestion cannot corrupt data.

Test direct and Docker execution separately.

Include these operational failure and startup checks:

- Docker startup when `./data/rag.duckdb` is absent;
- Docker bind-mount behavior for ingestion and database paths;
- concurrent CLI/web database access and the resulting lock behavior;
- Ollama unavailable or unreachable at startup and at query time;
- container restart with existing database, cache, and ingestion data;
- missing or invalid database and ingestion permissions;
- missing or invalid named volumes;
- no `.env`, database, WAL, or source document is committed to Git.

For Docker bind mounts, verify that the host database is a file rather than a
directory created accidentally by Compose.

## 7. Test quality

Add or improve behavior-based tests for:

- retrieval edge cases;
- source rollback;
- malformed extraction;
- dimension mismatch;
- empty index;
- settings validation;
- CLI commands;
- upload validation;
- session persistence;
- hop stopping;
- Ollama failures.

Raw line coverage is not sufficient.

## 8. Developer workflow

Review:

- `uv` lock and dependency synchronization;
- Docker build reproducibility;
- optional Docling/OCR dependencies;
- lint and formatting gates;
- test commands;
- Python version;
- cache and generated directories;
- `.gitignore`;
- README setup completeness.

Publish the baseline environment and commands in the review report:

```bash
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
docker compose build
docker compose run --rm rag ingest
docker compose run --rm rag ask "Health check query"
docker compose up web
```

Report the Python, uv, Docker, Compose, DuckDB, Ollama, and host-platform versions
used for each check. Use an isolated database and ingestion directory for destructive
or migration tests.

## 9. Documentation consistency

Check for contradictions among:

- README;
- architecture document;
- multi-hop chat plan;
- `.env.example`;
- Compose;
- CLI help;
- source defaults.

## 10. Review sequence

1. Establish the baseline: run existing tests, lint, formatting checks, Docker build,
   and direct/Docker smoke tests.
2. Produce a severity-ranked findings report and preserve the baseline evidence.
3. Fix or reject Blockers before feature work.
4. Fix ingestion and retrieval correctness blockers and Majors.
5. Fix configuration and Docker reliability Majors.
6. Implement chat persistence and the conversation-aware MVP.
7. Add retrieval evaluation and verify the quality thresholds.
8. Evaluate rewriting and the feature-gated second-hop foundation only for
   positive measurements.
9. Add UI/CLI polish and operational hardening.
10. Publish final architecture, migration, configuration, and test documentation.

Keep review findings separate from implementation changes in the report. Do not
mark a finding fixed until its verification test passes.

## Review reporting format

Report findings in this order:

1. finding ID;
2. severity;
3. status (`open`, `fixed`, `accepted`, or `deferred`);
4. affected component;
5. reproducible behavior or evidence;
6. root cause;
7. smallest fix;
8. verification test;
9. milestone or follow-up owner.

Severity levels:

- **Blocker:** corrupts data, exposes private content, or prevents core use.
- **Major:** incorrect answers or frequent runtime failure.
- **Minor:** maintainability, UX, or documentation debt.

## Review execution report

The baseline and findings below are a historical snapshot from the whole-project
review, before the later chat, query-contextualization, and second-hop work. The
test count and feature-status statements in that snapshot should not be read as
the current project status.

### Baseline

Executed on macOS with Python 3.11.13, uv 0.8.18, Docker 29.2.1, and Docker
Compose 5.0.2:

- `uv sync --locked`: passed
- `docker compose config --quiet`: passed
- `uv run pytest`: 52 passed
- `uv run ruff check src tests`: passed
- `uv run ruff format --check src tests`: passed
- `uv run ruff check .`: passed
- `uv run ruff format --check .`: passed
- `docker compose build`: passed for both `rag` and `web`
- Git tracked-file check: `.env`, DuckDB database/WAL files, and source documents
  are not tracked

Docker ingestion and web smoke tests require Ollama and were not run because an
external Ollama instance was not configured in this review environment.

### Findings

#### F-001

1. **Finding ID:** F-001
2. **Severity:** Major
3. **Status:** Fixed
4. **Affected component:** Ingestion and chunk lifecycle
5. **Reproducible behavior or evidence:** Index a supported file, remove that file
   from `RAG_INGEST_DIR`, and run ingestion again. [ingestion.py](/Users/claude/Documents/workspace/demos/duckdb-knowledge-base/src/duckdb_knowledge_base/ingestion.py)
   discovers only existing files and never deletes chunk rows whose source path is no
   longer in the folder.
6. **Root cause:** Ingestion replaces chunks only for sources it successfully sees;
   there is no reconciliation between the database source set and the discovered file
   set.
7. **Smallest fix:** After a successful folder scan/extraction, transactionally delete
   chunks for resolved source paths not present in the successful current file set.
   Empty or failed extraction should be deliberate: either delete the source only if
   the file was successfully processed as empty, or retain existing chunks after a
   malformed extraction.
8. **Verification test:** Add a test that indexes two sources, removes one file, reruns
   ingestion, and asserts `stats()` and search results contain only the remaining source.
9. **Milestone or follow-up owner:** Before retrieval evaluation; required for ingestion
   correctness.

#### F-002

1. **Finding ID:** F-002
2. **Severity:** Major
3. **Status:** Fixed
4. **Affected component:** Docling initialization and per-file ingestion
5. **Reproducible behavior or evidence:** A `DocumentConverter()` initialization error
   or `converter.convert()` exception aborts `ingest_folder()`. Pending sources are
   only flushed as they reach batch limits, and FTS/HNSW structures are recreated in
   `finally` after the abort.
6. **Root cause:** There is no per-file error boundary or fallback decision around
   Docling conversion. Constructor failures are not covered by the import fallback,
   and extraction exceptions abort the loop.
7. **Smallest fix:** Catch and report per-file conversion failures; either fall back to
   the existing PyMuPDF/native-OCR path or record the source as failed and continue.
   Preserve the source's existing chunks if extraction fails, and include failed file
   names/counts in the ingestion result.
8. **Verification test:** Mock a Docling constructor/convert failure and assert later
   files continue, failed sources retain existing chunks, and the CLI/UI reports the
   failure.
9. **Milestone or follow-up owner:** Ingestion correctness blocker before operational
   hardening.

#### F-003

1. **Finding ID:** F-003
2. **Severity:** Minor
3. **Status:** Fixed
4. **Affected component:** Retrieval provenance and answer API
5. **Reproducible behavior or evidence:** `SearchResult` contains source, content, and
   score, but the public `Answer` shape exposes only answer text and filenames. Chunk
   IDs are not preserved in retrieval results or reported to callers.
6. **Root cause:** The search tuple predates the planned provenance requirements and
   does not expose chunk identity.
7. **Smallest fix:** Extend retrieval results and `Answer` with chunk IDs and source
   provenance, while retaining the current fields for backward compatibility.
8. **Verification test:** Assert a retrieval result contains a stable chunk ID and that
   answer provenance includes only chunk IDs actually used for final context.
9. **Milestone or follow-up owner:** Conversation-aware chat implementation.

#### F-004

1. **Finding ID:** F-004
2. **Severity:** Minor
3. **Status:** Fixed
4. **Affected component:** Test suite and release evidence
5. **Reproducible behavior or evidence:** Existing tests validate store, chunking,
   upload validation, and configuration basics, but do not include a fixed retrieval
   corpus, Recall@6/MRR thresholds, retrieval latency measurement, or malformed
   extraction and Ollama-failure behavior.
6. **Root cause:** The test suite is unit-oriented and lacks behavior-based retrieval
   evaluation fixtures and operational failure coverage.
7. **Smallest fix:** Add a small fixed evaluation corpus and deterministic mocked
   Ollama tests first; then add source-removal, malformed-extraction, and Docker
   startup smoke coverage.
8. **Verification test:** Passed `test_fixed_retrieval_corpus_meets_quality_gates`,
   `test_unrelated_query_corpus_is_answered_as_insufficient`,
   `test_ask_reports_ollama_embedding_failure`,
   `test_ask_reports_ollama_chat_failure`,
   `test_ingest_folder_reconciles_removed_sources`, and
   `test_failed_extraction_retains_existing_source`.
9. **Milestone or follow-up owner:** Before enabling multi-hop globally.

### Documentation consistency

The documentation was revisited after the chat and retrieval features were
implemented. Current behavior and defaults are:

- Docker database path: `/data/rag.duckdb`
- Docker ingestion path: `/data/ingestion`
- Direct database default: `rag.duckdb`
- Direct ingestion default: `data/ingestion`
- Current chat persists sessions and bounded history in DuckDB.
- Default retrieval remains single-hop.
- Chat query contextualization is implemented as an opt-in stage; it runs only
  for chat turns with history and is disabled by default.
- Evidence-gap second-hop retrieval is a separate opt-in stage and is disabled
  by default.
- `evaluate-chat` and `evaluate-multi-hop` measure those stages separately.
- The starter evaluation corpus is small; broader measurements and manual
  answer/evidence review are still needed before enabling either stage by
  default.
