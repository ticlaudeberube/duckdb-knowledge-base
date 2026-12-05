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

Measure keyword-only, semantic-only, mixed, and unrelated queries.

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

1. Run existing tests, lint, and formatting checks.
2. Fix ingestion or retrieval correctness blockers.
3. Review configuration and Docker reliability.
4. Implement chat persistence and conversation-aware MVP.
5. Add retrieval evaluation and quality thresholds.
6. Add rewriting or second-hop behavior only for positive measurements.
7. Add UI/CLI polish and operational hardening.
8. Publish final architecture and configuration documentation.

## Review reporting format

Report findings in this order:

1. severity;
2. affected component;
3. reproducible behavior or evidence;
4. root cause;
5. smallest fix;
6. verification test.

Severity levels:

- **Blocker:** corrupts data, exposes private content, or prevents core use.
- **Major:** incorrect answers or frequent runtime failure.
- **Minor:** maintainability, UX, or documentation debt.
