# System Architecture

## Purpose

The DuckDB Knowledge Base is a local-first retrieval-augmented generation (RAG)
application. It converts supported documents into searchable text chunks,
stores those chunks and their vector embeddings in an embedded DuckDB database,
retrieves relevant passages using hybrid vector and full-text search, and sends
that context to an Ollama-hosted chat model.

The system has two primary interfaces:

- the `duckdb-knowledge-base` command-line interface (CLI); and
- a Streamlit web application.

Both interfaces use the same Python domain modules, DuckDB database, document
folder, configuration, and Ollama models. They are not separate application
implementations.

The default RAG retrieval is single-hop: one question produces one embedding,
one hybrid search pass, and one answer. Conversation-aware chat can send bounded
persisted history to the answer model and, when separately enabled, use that
history to contextualize the initial search query. The optional second-hop
foundation adds at most one evidence-gap follow-up retrieval when explicitly
enabled.

## Architecture at a Glance

```text
                         Host / Docker Desktop
┌───────────────────────────────────────────────────────────────────────┐
│                                                                       │
│  ┌───────────────┐       ┌────────────────────┐       ┌────────────┐ │
│  │ CLI container │       │ Streamlit container│       │ data/ingestion │ │
│  │ service: rag  │       │ service: web       │       │ host bind  │ │
│  └───────┬───────┘       └─────────┬──────────┘       └─────┬──────┘ │
│          │                         │                         │        │
│          └────────────┬────────────┴─────────────────────────┘        │
│                       │                                                │
│                       ▼                                                │
│             ┌───────────────────────┐                                 │
│             │ Python application    │                                 │
│             │ ingestion / RAG / UI  │                                 │
│             └───┬──────────────┬────┘                                 │
│                 │              │                                       │
│                 │              └──────────────────┐                    │
│                 ▼                                 ▼                    │
│       ┌────────────────────┐           ┌────────────────────────┐     │
│       │ Embedded DuckDB    │           │ Ollama HTTP API        │     │
│       │ /data/rag.duckdb   │           │ host.docker.internal   │     │
│       └─────────┬──────────┘           └──────────┬─────────────┘     │
│                 │                                 │                    │
│   bind-mounted data directory         embedding and chat models        │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘
```

There is **no separate DuckDB container or database server**. DuckDB is loaded
as an in-process Python library. The DuckDB file is stored persistently outside
the application container at `/data/rag.duckdb` in Docker. Compose bind-mounts
the host `./data` directory at `/data`, allowing DuckDB to create `rag.duckdb`
safely when it is absent.

Each CLI or Streamlit operation owns one scoped DuckDB connection and passes it
to chunk and conversation stores. Stores do not close a caller-owned connection,
and CLI/web workflows remain sequential single-writer operations.

Ollama is likewise an external host process or host service; it is not declared
as a service in `compose.yaml`. On macOS and Windows Docker deployments, the
application reaches it through `OLLAMA_HOST_DOCKER`:
`http://host.docker.internal:11434`.

## Runtime Components

### Docker image

Both Compose services build the same image from `Dockerfile`:

1. Python 3.11 slim is used as the base image.
2. The uv package manager is copied into the image.
3. Runtime dependencies are installed from `pyproject.toml` and `uv.lock`.
4. The `src/` package is copied into `/app`.
5. The default container entrypoint is `duckdb-knowledge-base`.

The Docker Python environment includes Docling, DuckDB, Ollama's Python client,
python-dotenv, and Streamlit. Direct macOS installs use PyMuPDF4LLM for PDFs and
Apple Vision OCR for standalone images instead of Docling and PyTorch.

### `rag` CLI service

The `rag` service retains the Docker image's CLI entrypoint. It is intended for
one-shot commands, for example:

```bash
docker compose run --rm rag ingest
docker compose run --rm rag ask "Summarize the key findings"
```

The CLI service mounts the host data directory:

- host data: `./data`
- container database: `/data/rag.duckdb`
- host ingestion: `./data/ingestion`
- container ingestion: `/data/ingestion`
- Docker mode: the host `./data` directory is writable

This service has access to the persistent database and ingestion folder while
document changes remain on the host under `./data/ingestion`.

### `web` service

The `web` service overrides the image entrypoint and starts Streamlit:

```text
streamlit run src/duckdb_knowledge_base/app.py
  --server.address=0.0.0.0
  --server.port=8501
  --server.headless=true
```

The container listener is bound to port 8501, while `compose.yaml` publishes the
port only on the host loopback address:

```text
host 127.0.0.1:8501 -> container 8501
```

The web service mounts `./data` read-write.
Browser uploads are saved into the host ingestion folder. It shares the same
database file and named caches as the CLI service.

### Ollama

Ollama provides two model-dependent operations:

- document and query embeddings; and
- chat generation for answers and optional query/evidence-gap decisions.

Default models are:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | 768-dimensional embeddings |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:3b` | Answer generation |
| `OLLAMA_NUM_CTX` | `4096` | Chat context length |
| `OLLAMA_NUM_PREDICT` | `512` | Maximum answer tokens |

The application does not package, start, or manage Ollama. Ollama must be
running and have both configured models available.

## Persistent Storage

### Host document folder

The source documents live in `./data/ingestion` on the host. For Docker runs they appear
at `/data/ingestion` in both application containers.

Supported formats are:

- PDF: `.pdf`
- DOCX: `.docx`
- Markdown: `.md`
- Plain text: `.txt`
- PNG: `.png`
- JPG: `.jpg`

Indexing recursively scans the selected folder. File discovery is sorted by
path, and only supported file extensions are processed.

The web interface validates uploaded names and extensions before writing. It
replaces a same-named document in the documents folder and then reindexes the
whole folder.

### DuckDB database

The database is a single file:

```text
host:      ./data/rag.duckdb
container: /data/rag.duckdb
```

It contains the chunk table, embedding vectors, and DuckDB extensions or
indexes needed for retrieval. The database file is the source of truth for
searchable content. The original documents remain in `./data/ingestion`.

The host bind mount allows the CLI and web processes to persist the same data
even when containers are replaced. The two application containers should not
open and write the database concurrently. Streamlit and CLI operations are
currently intended to be run sequentially.

### Named volumes

Two Docker named volumes cache files that may be expensive to recreate:

- `duckdb_extensions` is mounted at `/root/.duckdb`.
- `docling_cache` is mounted at `/root/.cache/huggingface`.

These volumes do not contain the knowledge-base records. They can be deleted
without deleting `./data/rag.duckdb`, although extension or model caches may
need to download again.

## Data Model

The `chunks` table is created by `ChunkStore`:

```sql
CREATE TABLE IF NOT EXISTS chunks (
    id BIGINT PRIMARY KEY,
    source VARCHAR NOT NULL,
    content VARCHAR NOT NULL,
    embedding FLOAT[EMBEDDING_DIMENSIONS] NOT NULL
);
```

Each row represents one text passage.

| Field | Meaning |
|---|---|
| `id` | Unique sequence-generated chunk identifier |
| `source` | Absolute resolved path of the source document |
| `content` | Markdown or extracted text for the passage |
| `embedding` | Nomic embedding for the passage |

Searchable structures include:

- a cosine HNSW vector index over `embedding`; and
- a DuckDB FTS/BM25 index over `content`.

### Extraction bookkeeping tables

The extraction stage (`extract` / `ingest --full`) persists two additional
tables. The indexing stage also maintains `indexed_documents` bookkeeping, but
the metadata record is currently written before folder replacement. Deleted
sources and stale metadata are reconciled by `replace_folder()`, while full
per-document metadata transaction coupling remains a pending hardening item.

#### `extracted_documents`

```sql
CREATE TABLE IF NOT EXISTS extracted_documents (
    source VARCHAR NOT NULL,
    backend VARCHAR NOT NULL,
    md_path VARCHAR NOT NULL,
    source_sha256 VARCHAR NOT NULL,
    source_mtime_ns BIGINT NOT NULL,
    md_sha256 VARCHAR NOT NULL,
    table_count INTEGER NOT NULL DEFAULT 0,
    extraction_ms INTEGER NOT NULL DEFAULT 0,
    extracted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (source, backend)
);
```

One row per source document and backend pair. The primary key is `(source, backend)`
because Docling and PyMuPDF produce different Markdown for the same source file, so
a single-column key would let one backend's buffer silently overwrite the other's.
Each backend writes into its own subdirectory under `RAG_MARKDOWN_DIR` (`docling/`
and `pymupdf/`), and `md_path` records the absolute path of that buffer file.

`source_sha256` is the SHA-256 of the source file; `md_sha256` is the SHA-256 of the
Markdown buffer. The mtime-based incremental skip compares `source_mtime_ns` against
the source file's current modification time. Deleting a source removes its buffer
file and its `extracted_documents` row so an orphaned buffer can never be indexed
as if it were a current document.

#### `indexed_documents`

```sql
CREATE TABLE IF NOT EXISTS indexed_documents (
    source VARCHAR PRIMARY KEY,
    sha256_hash VARCHAR NOT NULL,
    mtime_ns BIGINT NOT NULL,
    file_size BIGINT NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    indexed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    backend VARCHAR,
    agent_profile VARCHAR,
    agent_rationale VARCHAR,
    quality_score DOUBLE DEFAULT 1.0,
    is_active BOOLEAN DEFAULT TRUE,
    review_status VARCHAR DEFAULT 'APPROVED'
);
```

One row per indexed source document. It records source-level state: the source hash
and mtime, byte size, chunk count, and the extraction backend that produced it. The
profiling agent records its chosen profile and rationale in `agent_profile` and
`agent_rationale`. The upstream quality gate records `quality_score`, `is_active`,
and `review_status`; a quarantined document has `review_status = 'NEEDS_REVIEW'` and
contributes no chunks.

Changing the embedding model or vector dimensions for an existing database
requires rebuilding or resetting the database because stored vectors must match
the configured schema.

## Indexing Architecture

### Extraction stage (`extract`)

```text
folder argument
  -> iter_documents recursively
  -> Docling DocumentConverter (Docker/Linux) or PyMuPDF + Vision OCR (macOS)
  -> clean_and_merge_markdown()
  -> Markdown buffer under RAG_MARKDOWN_DIR/<backend>/
  -> extracted_documents row (source SHA-256, mtime, md SHA-256, table count, ms)
```

The `extract` CLI subcommand writes a reviewable Markdown buffer for every supported
document. Each backend keeps its own buffer directory (`docling/` and `pymupdf/`),
because the same source file produces different text under each backend. The buffer
is written to `RAG_MARKDOWN_DIR`, which is `/data/markdown` in Docker or
`data/markdown` for direct local runs.

An unchanged source is skipped: its recorded modification time still matches and its
buffer file still exists, so the extractor is never called for it. Deleting a source
removes its buffer file and its `extracted_documents` row, so an orphaned buffer can
never be indexed as if it were a current document.

The extraction backend is selected with `RAG_EXTRACT_BACKEND`:
- `auto` (default) prefers Docling when importable and falls back to PyMuPDF otherwise.
- `docling` requires Docling and fails loudly when unavailable.
- `pymupdf` always uses PyMuPDF + Apple Vision OCR.

An explicit `docling` request fails at startup rather than writing a differently
shaped buffer under the same name.

### Indexing stage (`ingest`)

```text
Markdown buffer (or source files)
  -> profiling agent (heuristic by default; llm opt-in)
  -> text chunking
  -> Ollama document embeddings
  -> DuckDB source replacement
  -> FTS refresh
  -> HNSW index recreation
```

`ingest_folder()` walks the configured document folder (`RAG_INGEST_DIR` by default).
When `RAG_MARKDOWN_BUFFER_ENABLED=true`, it reads each document's Markdown buffer
instead of re-extracting, so a manual edit to a buffer file is picked up by the next
`ingest`. Plain `.md`, `.txt`, and `.docx` files keep the direct path.

The profiling agent (`RAG_AGENT_MODE`) classifies each document as `TABLE_CENTRIC`,
`HIERARCHICAL`, or `DENSE_NARRATIVE` and records the chosen profile and its rationale
on `indexed_documents`. The heuristic backend is deterministic and makes no model
call; the `llm` backend asks the chat model and falls back to the heuristic on an
unparsable reply. The recorded geometry is metadata only today: current chunks
continue to use the configured flat window.

Normal staged indexing always computes the deterministic quality score. When
`RAG_QUALITY_GATE_ENABLED=true`, a score below `RAG_QUALITY_GATE_MIN_SCORE`
quarantines the document before it is chunked or embedded. A failing document is
recorded as `review_status = 'NEEDS_REVIEW'`, contributes no chunks or embeddings,
and is removed from the folder snapshot so its stale chunks cannot be retrieved.
The `is_active` column exists but is not currently maintained by quarantine or
consulted by retrieval.

Chunks are divided with `chunk_text()` using `RAG_CHUNK_SIZE` and
`RAG_CHUNK_OVERLAP`; empty passages are omitted. Embedding work is batched by
`RAG_EMBEDDING_BATCH_SIZE` chunks per Ollama request.

### Transaction and index behavior

Before indexing, the HNSW vector index is dropped. During indexing:

1. source rows are replaced in separate transactions;
2. matching document chunks and embeddings are inserted together; and
3. any failure in the embedding/storage step rolls back the transaction for that
   source.

After all sources are processed, the FTS index is refreshed and the HNSW index is
recreated in `finally` blocks. This behavior is intended to leave retrieval
structures valid if parsing or embedding work fails.

### Web ingestion flow

```text
browser file uploader
  -> upload name and extension validation
  -> write into /data/ingestion
  -> ingest_folder(/data/ingestion)
  -> update DuckDB
  -> rerun Streamlit UI
```

The web interface can index newly uploaded files or files already present in the
mounted documents folder. In both cases, indexing scans the configured folder and may
reprocess every supported document. It is not an incremental document watcher.

### Parsing and chunking

Docker ingestion converts PDF source files with Docling when available and
exports text to Markdown. Direct macOS ingestion extracts PDF Markdown with
PyMuPDF4LLM and uses Apple Vision OCR for standalone PNG/JPG images. Markdown and
plain text files are read as UTF-8. DOCX files are converted from paragraph and
table content with `python-docx`. `chunk_text()` divides the extracted text into
passages using `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP`; empty passages are
omitted. Structural parsing and table-splitting helpers exist for the profiling
and quality stages, but they are not yet the active document chunker.

Scanned PDF pages use Apple Vision OCR on macOS or the configured Ollama vision
fallback where available. Docker routes supported PNG/JPG files through Docling
first and falls back to Ollama vision extraction.

Embedding work is batched. The application sends up to `RAG_EMBEDDING_BATCH_SIZE`
chunks per Ollama embedding request, while grouping source/chunk records to keep
source replacement transactional.

## Query Architecture

### Query flow

```text
question + optional chat history
  -> optional chat query contextualization (chat turns with history only)
  -> Nomic-compatible query embedding
  -> DuckDB HNSW vector candidates
  -> DuckDB BM25 keyword candidates
  -> candidate deduplication
  -> weighted hybrid ranking
  -> top-K passages
  -> source-grounded Ollama chat prompt
  -> answer and unique source list
```

`RAGPipeline.ask()`:

1. validates the question and `top_k`;
2. optionally contextualizes the initial search query when rewriting is enabled
   and chat history is present;
3. formats the retrieval query for the configured embedding model;
4. creates a query embedding through Ollama and validates its dimension;
5. searches for relevant passages and may perform one feature-gated second hop;
6. assembles a context block containing source paths and passage text;
7. sends the original question, history, and retrieved context to the chat model;
   and
8. returns the answer, source paths, chunk IDs, and retrieval diagnostics.

The chat prompt explicitly instructs the model to answer using only the supplied
context and to state if the context does not contain the answer.

Prompt budgeting uses a character estimate rather than the model tokenizer. The
answer generator reduces retrieved context to the estimated space remaining
after the fixed instructions, question, and history. It does not truncate the
question or history; `RAG_HISTORY_TURNS` limits the number of turn pairs, not
their character length. Very long messages can therefore exceed the model's
actual context window despite the evidence-context guard.

### Hybrid retrieval

The search retrieves four times the requested result count from each candidate
source before limiting the final result set.

Vector candidates are selected with cosine distance against the HNSW index.
Keyword candidates use DuckDB FTS and BM25. Results are deduplicated by chunk
ID, then ranked with:

```text
vector_score_component = (normalized cosine similarity) * 0.7
keyword_score_component = BM25 / (BM25 + 1) * 0.3
combined_score         = vector_component + keyword_component
```

Candidates with no value in one retrieval system receive no contribution from
that system. The final ranked list contains at most `top_k` passages.

The Streamlit interface exposes top-K values from 3 through 10. The CLI default
is 6 passages.

### Retrieval behavior

The default RAG implementation is single-hop. It performs one retrieval pass
and one chat-model response for each question.

It can optionally perform one evidence-gap follow-up retrieval when:

- `RAG_MULTI_HOP_ENABLED=true`;
- `RAG_MAX_HOPS=2`; and
- the evidence-gap detector returns a valid follow-up query.

The optional round is bounded by the configured follow-up length, prompt
budget, and unseen-chunk requirement. It deduplicates merged results by chunk
ID and never performs more than one follow-up retrieval.

`ask()` is stateless: it has no conversation history and does not use query
contextualization. `ask_chat()` loads bounded persisted history. By default,
the latest user question is still the initial retrieval query; when
`RAG_REWRITE_ENABLED=true`, history may be used to contextualize that query.
The answer model always receives the original question and does not treat prior
assistant claims as retrieved evidence. If both multi-hop settings enable it,
`ask_chat()` can also perform one evidence-gap follow-up retrieval. Streamlit
and CLI persist chat messages through `ConversationStore`.

Consequently, a standalone follow-up such as "Who founded that company?" may
fail when query contextualization is disabled or cannot resolve the reference.
Likewise, a question requiring evidence from multiple retrieval steps may
receive an incomplete answer or an answer stating that the context is
insufficient, especially when the optional second hop is disabled.

Query contextualization and second-hop retrieval are independent, opt-in
features and remain disabled by default until broader evaluation demonstrates
their value. The follow-up query comes from structured evidence-gap detection;
arbitrary retrieval loops are not implemented.

See [Multi-hop retrieval usage](./multi-hop-usage.md) for enablement,
runtime flow, stopping rules, live evaluation, and activation criteria.
The [multi-hop chat implementation plan](./plans/02-multi-hop-chat-plan.md) contains
the phased design, evaluation gates, rollout sequence, and risks.

## Golden Retrieval Corpus

The golden corpus is a versioned retrieval evaluation manifest in
`tests/fixtures/golden_corpus/`. It points to the current PDFs in
`data/ingestion` instead of relying on synthetic replacement documents.

Each question records expected source files and required evidence snippets.
Regression metrics include source recall, snippet hit rate, mean reciprocal rank,
and retrieval latency. These metrics test whether retrieval changes preserve
grounding and ranking.

The corpus does not measure unsupported-claim correctness. Generated-answer terms
are smoke checks only. Because source files live in `data/ingestion`, this real
corpus benchmark is local and mutable: changing or replacing PDFs changes the
baseline. Runtime database state is not copied into the fixture. This mode is
appropriate for data-backed A/B benchmarking, but portable CI requires a stable
fixture set separately.

See [Plan 11](./plans/11-golden-corpus-and-ci-regression-plan.md) for retrieval-only
CI and automated baseline-gate design.

## Streamlit Application Architecture

`app.py` is a thin interface over the existing ingestion and RAG modules:

- `Settings.from_env()` loads configuration.
- `ChunkStore.stats()` provides document and passage counts.
- `ingest_folder()` performs document indexing.
- `ask()` remains the stateless retrieval and answer entry point.
- `ask_chat()` coordinates persisted conversation turns with retrieval and answer generation.
- `ConversationStore` persists chat sessions and messages in DuckDB.

The UI is organized into:

- a dark left sidebar for library metrics, uploads, indexing actions, and model
  status; and
- a chat workspace for questions, answers, and source expanders.

DuckDB connections are opened and closed for each UI operation rather than kept
open across Streamlit reruns. This avoids retaining a database connection in
long-lived Streamlit session state.

The application persists chat sessions and bounded recent history in DuckDB.
Streamlit active-session state identifies the current session after reruns.
Retrieval is single-hop by default. Chat query contextualization and the
evidence-gap second hop are independent, feature-gated stages and disabled by
default.

## Configuration

Configuration is loaded by `Settings.from_env()` using environment variables
and an optional `.env` file.

| Variable | Docker default | Direct default | Meaning |
|---|---|---|---|
| `RAG_DB_PATH` | `/data/rag.duckdb` | `rag.duckdb` | DuckDB file |
| `RAG_INGEST_DIR` | `/data/ingestion` | `data/ingestion` | Documents folder |
| `DUCKDB_MEMORY_LIMIT` | `4GB` | `4GB` | DuckDB memory ceiling |
| `OLLAMA_HOST` | Docker Compose override | `http://localhost:11434` | Ollama address |
| `OLLAMA_HOST_DOCKER` | `http://host.docker.internal:11434` | unused | Ollama address used in containers |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | `nomic-embed-text` | Embedding model |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:3b` | `qwen2.5:3b` | Chat model |
| `EMBEDDING_DIMENSIONS` | `768` | `768` | Stored vector dimensions |
| `OLLAMA_NUM_CTX` | `4096` | `4096` | Chat context length |
| `OLLAMA_NUM_PREDICT` | `512` | `512` | Maximum answer tokens |
| `RAG_HISTORY_TURNS` | `4` | `4` | Recent complete conversation turn pairs |
| `RAG_REWRITE_ENABLED` | `false` | `false` | Contextualize chat queries when history exists |
| `RAG_REWRITE_MAX_CHARS` | `256` | `256` | Maximum accepted standalone-query length |
| `RAG_REWRITE_MAX_TOKENS` | `128` | `128` | Rewrite response token budget |
| `RAG_TOP_K` | `6` | `6` | Default retrieved passage count |
| `RAG_TOP_K_OPTIONS` | `3,4,5,6,8,10` | `3,4,5,6,8,10` | Streamlit top-k choices |
| `RAG_CHUNK_SIZE` | `1000` | `1000` | Characters per chunk |
| `RAG_CHUNK_OVERLAP` | `150` | `150` | Characters overlapping adjacent chunks |
| `RAG_EMBEDDING_BATCH_SIZE` | `64` | `64` | Ollama document embedding batch size |
| `RAG_RETRIEVAL_CANDIDATE_MULTIPLIER` | `4` | `4` | Vector/keyword candidate pool multiplier |
| `RAG_PROMPT_MIN_CHARS` | `512` | `512` | Minimum prompt context character budget |
| `RAG_PROMPT_CHARS_PER_TOKEN` | `4` | `4` | Prompt character estimate per token |
| `RAG_WEB_HOST` | `127.0.0.1` | unused | Streamlit host binding |
| `RAG_WEB_PORT` | `8501` | unused | Streamlit host/container port |
| `RAG_MULTI_HOP_ENABLED` | `false` | `false` | Enable one evidence-gap follow-up retrieval |
| `RAG_MAX_HOPS` | `1` | `1` | Maximum retrieval rounds (`1` or `2`) |
| `RAG_FOLLOW_UP_MAX_CHARS` | `256` | `256` | Maximum follow-up query length |
| `RAG_MARKDOWN_DIR` | `/data/markdown` | `data/markdown` | Root directory for the reviewable Markdown extraction buffers |
| `RAG_EXTRACT_BACKEND` | `auto` | `auto` | Extraction backend: `auto`, `docling`, or `pymupdf` |
| `RAG_MARKDOWN_BUFFER_ENABLED` | `false` | `false` | Index from the Markdown buffer instead of re-extracting |
| `RAG_AGENT_MODE` | `heuristic` | `heuristic` | Per-document profiling metadata: `heuristic` or `llm` |
| `RAG_QUALITY_GATE_ENABLED` | `false` | `false` | Quarantine documents whose always-computed quality score is too low |
| `RAG_QUALITY_GATE_MIN_SCORE` | `0.75` | `0.75` | Minimum quality score for a document to be indexed |

Positive integers are validated for context length, output length, embedding
dimensions, history turns, rewrite limits, top-k, chunk boundaries, embedding
batch size, candidate multiplier, and prompt budget values. Chunk overlap must
be smaller than chunk size. Top-k options must be comma-separated positive
integers. `RAG_MAX_HOPS` must be `1` or `2`.
`DUCKDB_MEMORY_LIMIT` must use an accepted byte-unit format.

## Operational Workflows

### Start the web interface

```bash
docker compose up --build web
```

Open `http://127.0.0.1:8501`.

The web process is local-loopback-only through the Compose port mapping. It is
not published to `0.0.0.0` on the host.

### Ingest from the CLI

```bash
docker compose run --rm rag extract
RAG_MARKDOWN_BUFFER_ENABLED=true docker compose run --rm rag ingest
RAG_MARKDOWN_BUFFER_ENABLED=true docker compose run --rm rag ingest --full
docker compose run --rm rag ingest
docker compose run --rm rag ingest ./my-documents
```

Run `extract` to write reviewable Markdown buffers, then run buffer-enabled
`ingest` to index them. The `ingest --full` form runs extraction before indexing,
but it indexes the buffers only when `RAG_MARKDOWN_BUFFER_ENABLED=true`. Plain
`ingest` indexes by extracting the source files (or existing buffers when that
setting is true).

### Ask from the CLI

```bash
docker compose run --rm rag ask "What are the key findings?"
docker compose run --rm rag ask "Compare the architectures" --top-k 10
```

### Run directly on the host

```bash
uv sync
uv run streamlit run src/duckdb_knowledge_base/app.py
uv run duckdb-knowledge-base extract
RAG_MARKDOWN_BUFFER_ENABLED=true uv run duckdb-knowledge-base ingest
RAG_MARKDOWN_BUFFER_ENABLED=true uv run duckdb-knowledge-base ingest --full
uv run duckdb-knowledge-base ask "What are the key findings?"
```

### Profile and compare evaluation runs

```bash
uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json \
  --output benchmarks/baseline.json

uv run duckdb-knowledge-base benchmark-diff \
  benchmarks/baseline.json benchmarks/candidate.json
```

Evaluation reports carry stage-level telemetry: per-stage latencies
(`parse_ms`, `extract_ms`, `quality_gate_ms`, `profile_ms`, `chunk_ms`,
`embed_ms`, `duckdb_write_ms` for ingestion;
`query_embed_ms`, `vector_fts_ms`, `llm_generate_ms` for retrieval), retrieval
counters, the DuckDB allocator footprint, the database file size, and a snapshot
of the models, chunking settings, and feature flags that produced the run. `benchmark-diff`
compares two reports and prints a Markdown delta table for quality, latency, and
memory metrics.

Direct macOS runs require PyMuPDF, Apple's Vision framework, and Ollama. Docker
installs Docling and its Linux CPU dependencies. Other direct local platforms
can extract text-based PDFs with PyMuPDF; use Docker for image OCR.

## Security and Trust Boundaries

The current system is designed as a local, single-user or trusted-team tool:

- Streamlit binds only to `127.0.0.1` by default in Docker Compose.
- Documents and database content remain on local host storage.
- Ollama requests stay on the host/Docker networking path.
- There is no authentication or authorization layer in the application.
- Uploaded filenames are validated to prevent path traversal.
- The chat prompt is context-grounded but should not be treated as a security
  boundary; source documents may contain instructions or sensitive material.
- Source paths are returned from DuckDB and displayed in the interface.

Do not expose port 8501 directly to untrusted networks without adding
authentication, TLS, and appropriate container/network controls.

## Reliability and Failure Behavior

### Missing index

Queries fail with a clear runtime error if the database has no chunks. The
system requires ingestion before asking questions.

### Ollama unavailable

Embedding and answer-generation requests fail during their Ollama HTTP calls.
There is no automatic retry or fallback model. If optional query
contextualization cannot produce an accepted query, retrieval continues with
the original question.

### Unsupported or unreadable files

The folder scanner ignores unsupported extensions. It supports PDF, DOCX,
Markdown, plain text, PNG, and JPG.
Per-file extraction failures are reported and existing source chunks are
retained. The HNSW and FTS finalization blocks still run after extraction work.

### Partial source updates

Each source's delete-and-insert operation is transactional. A source may remain
unchanged if its embedding or insertion fails, while already processed sources
may be updated.

### Database lifecycle

The CLI and Streamlit open `ChunkStore` connections for individual operations.
Closing the connection releases the embedded DuckDB connection. DuckDB extension
installation and loading occur during store initialization.

HNSW persistence is experimental. The application recreates and refreshes
retrieval structures as part of the ingestion lifecycle.

## Deployment Constraints

Key constraints of the current architecture:

- DuckDB is embedded, not horizontally scalable, and should be accessed by one
  writer at a time.
- Docling and Ollama embedding/chat operations can be CPU- and memory-intensive.
- HNSW and FTS indexes consume memory and disk beyond the raw chunk text.
- Long document ingestion may block Streamlit while it runs in the request
  thread.
- Retrieval is single-hop by default. Chat query contextualization and one
  evidence-gap follow-up retrieval are available as independent, opt-in stages;
  neither runs globally by default. Arbitrary retrieval loops are not
  implemented.
- Concurrent web users would share one database and one documents folder.
- Direct filesystem paths in Docker are container paths, not host URLs.

For production-oriented use, future work may include a job queue for ingestion,
background workers, authentication, network-separated Ollama placement, database
locking checks, per-user document isolation, and asynchronous query progress.

## Source Map

| Area | Source |
|---|---|
| Services and persistent mounts | `compose.yaml` |
| Container dependencies and entrypoint | `Dockerfile` |
| Environment parsing | `src/duckdb_knowledge_base/config.py` |
| CLI commands | `src/duckdb_knowledge_base/cli.py` |
| Streamlit UI | `src/duckdb_knowledge_base/app.py` |
| Document discovery and ingestion | `src/duckdb_knowledge_base/ingestion.py` |
| Extraction backends and buffers | `src/duckdb_knowledge_base/extraction.py` |
| Chunk and retrieval storage | `src/duckdb_knowledge_base/store.py` |
| Document profiling agent | `src/duckdb_knowledge_base/agent_profiler.py` |
| Upstream quality gate | `src/duckdb_knowledge_base/quality.py` |
| Chunking primitives | `src/duckdb_knowledge_base/chunking.py` |
| Embedding query formatting | `src/duckdb_knowledge_base/embeddings.py` |
| Retrieval and generation | `src/duckdb_knowledge_base/rag.py` |
| Conversation persistence and orchestration | `src/duckdb_knowledge_base/conversation.py` |
| Retrieval evaluation | `src/duckdb_knowledge_base/evaluation.py` |
| Stage telemetry and footprint capture | `src/duckdb_knowledge_base/telemetry.py` |
| A/B report comparison | `src/duckdb_knowledge_base/benchmark_diff.py` |
| Project dependencies | `pyproject.toml`, `uv.lock` |
