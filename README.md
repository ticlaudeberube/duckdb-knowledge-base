# DuckDB Knowledge Base

A local document question-answering app. Docling extracts PDF content in Docker;
direct macOS installs use `pymupdf4llm` for PDFs and Apple's Vision OCR for
standalone images. Ollama creates embeddings and answers questions, and DuckDB
stores chunks and performs hybrid vector/full-text retrieval.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Docker with Compose (recommended on Intel macOS)
- [Ollama](https://ollama.com/) running locally

## Setup with Docker

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
mkdir -p data/ingestion
```

Docker runs the Python app and embedded DuckDB together, persisting the database
under `./data/rag.duckdb`. Ollama remains on the host; on macOS, the container
connects to it through `host.docker.internal`. Compose mounts the host `./data`
directory, so an absent database is created by DuckDB instead of Docker creating
`rag.duckdb` as a directory.

Docker Compose reads the root `.env` automatically. Update it to change model
names or the DuckDB memory limit; `.env.example` documents the expected values.
The same file is loaded by the CLI and web app for direct `uv` runs.
`OLLAMA_HOST` is for direct local runs; `OLLAMA_HOST_DOCKER` is the address
Compose passes to the container.

The CPU-friendly defaults are `qwen2.5:3b` for chat and `nomic-embed-text` for
embeddings. Nomic uses 768-dimensional vectors and task prefixes for queries and
documents. Chat generation is limited to a 4K context and 512 output tokens to
reduce CPU work and memory use.

## Use the web app with Docker

Start the Streamlit interface at <http://localhost:8501>:

```bash
docker compose up --build web
```


## Use the CLI with Docker

Put supported documents under `data/ingestion/`, then run:

```bash
docker compose run --rm rag ingest
docker compose run --rm rag ask "Summarize the key findings"
```

The Docker service mounts `data/ingestion` as its document folder. To ingest a
different host folder, copy its files into that folder or add an explicit
Compose mount; a path passed to `ingest` is resolved inside the container. The
database and persistent HNSW index are stored in `./data/rag.duckdb`. The
ingestion scanner accepts PDF, DOCX, Markdown, plain text, PNG, and JPG files,
but image extraction currently depends on the platform as described below.

On macOS, direct `uv` ingestion uses `pymupdf4llm` for PDFs (clean Markdown with inferred headings) and Apple's built-in Vision OCR for empty scanned pages and standalone PNG/JPG images. `pymupdf4llm` must be installed (`uv sync --active`). OCR language preferences come from `RAG_OCR_LANGUAGES`. Docker uses Docling for PDFs and supported images when available, with an Ollama vision-model fallback for images and scanned content; configure the fallback with `OLLAMA_VISION_MODEL`.

To test Apple Vision OCR independently on macOS:

```bash
uv run data/image-ingestion/apple-vision-to-markdown.py data/image-ingestion/image-test.png
uv run data/image-ingestion/apple-vision-to-markdown.py path/to/image.jpg --languages en-US fr-FR --recognition accurate -o path/to/output.md
```

Without `-o`, the script writes beside the source image as
`apple-vision-<filename>.md`.

See [Apple Vision OCR How-To](./data/image-ingestion/apple-vision-how-to.md)
for the full parameter reference and examples.

```bash
uv sync
uv run streamlit run src/duckdb_knowledge_base/app.py
```

The CLI remains available:

```bash
uv run duckdb-knowledge-base ingest
uv run duckdb-knowledge-base ask "Summarize the key findings"
```

## Ingest documents locally

For direct `uv` runs without Docker, use the same `ingest` command. Ollama must be running on your host.

### 1. Start Ollama and pull the embedding model

```bash
ollama pull nomic-embed-text
ollama serve   # if Ollama is not already running
```

### 2. Prepare your documents

Create the default documents folder and add supported files:

```bash
mkdir -p data/ingestion
# copy your PDFs, DOCX, Markdown, plain text, PNG, or JPG files here
```

Supported file types: PDF, DOCX, Markdown, plain text, PNG, and JPG.

### 3. Install dependencies and ingest

```bash
uv sync
uv run duckdb-knowledge-base ingest
```

This scans `data/ingestion`, extracts text from each document, chunks it, embeds the chunks via Ollama, and stores everything in `./data/rag.duckdb`.

### Re-index every document

To rebuild the database and rescan every supported document in one command:

```bash
uv run python scripts/reindex.py
```

The script asks for confirmation before rebuilding. An optional folder argument
limits ingestion to that path:

```bash
uv run python scripts/reindex.py ./my-documents
```

### 4. Two-stage extraction and buffer indexing (optional)

Write reviewable Markdown buffers first, then enable the buffer for indexing:

```bash
uv run duckdb-knowledge-base extract
RAG_MARKDOWN_BUFFER_ENABLED=true uv run duckdb-knowledge-base ingest
```

To run extraction and indexing in one command, enable the buffer and use
`--full`:

```bash
RAG_MARKDOWN_BUFFER_ENABLED=true uv run duckdb-knowledge-base ingest --full
```

Without `RAG_MARKDOWN_BUFFER_ENABLED=true`, `ingest --full` runs the extraction
stage and then indexes by extracting each source again. `extract` writes buffers
under `data/markdown/<backend>/` (one per extraction backend). On macOS this
uses `pymupdf4llm` for PDFs and Apple Vision OCR for standalone images; on
Linux/Docker it uses Docling for PDFs when available. You can open a buffer
`.md`, correct it manually, then run buffer-enabled `ingest` to pick up the
edit.

**Per-file extraction** (use `--force` to re-extract despite an unchanged mtime):

```bash
uv run duckdb-knowledge-base extract data/ingestion/my-document.pdf --force
```

**Choose a backend explicitly:**

```bash
uv run duckdb-knowledge-base extract --backend pymupdf
uv run duckdb-knowledge-base extract --backend docling
```

**Install pymupdf4llm** (required for PDF extraction on direct macOS runs):

```bash
uv sync --active
# or
uv pip install --active 'pymupdf4llm>=0.9.0'
```

### 5. Ingest a different folder

By default `ingest` scans `RAG_INGEST_DIR` (`data/ingestion`). Point it elsewhere with a folder argument:

```bash
uv run duckdb-knowledge-base ingest ./my-documents
```

Or override via environment:

```bash
RAG_INGEST_DIR=./my-documents uv run duckdb-knowledge-base ingest
```

### 6. Verify ingestion

Ask a question against your index:

```bash
uv run duckdb-knowledge-base ask "What is this about?"
```

Or open the Streamlit UI to use chat and the **Audit & Quality** dashboard:

```bash
uv run streamlit run src/duckdb_knowledge_base/app.py
```

Re-running `ingest` skips unchanged sources by file size and mtime. Use
`--verify-hashes` for SHA-256 verification or `--force` to reprocess every file.
`status` lists the current per-document state; deleted sources are removed from
the chunk and metadata tables unless `--keep-missing` is supplied. With
Markdown-buffer indexing enabled, editing a buffer invalidates that document's
indexed content and causes it to be re-chunked on the next `ingest` run.

To persist a conversation:

```bash
uv run duckdb-knowledge-base chat
uv run duckdb-knowledge-base chat --session <session-id>
uv run duckdb-knowledge-base chat --new
```

Run the feature-gated multi-hop evaluation against a corpus:

```bash
uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json \
  --output benchmarks/baseline.json
```

Compare raw-question and history-contextualized retrieval separately:

```bash
uv run duckdb-knowledge-base evaluate-chat \
  --corpus docs/evaluations/multi-hop-corpus.json \
  --output benchmarks/chat-baseline.json
```

`evaluate-multi-hop` compares single-hop and two-hop runs with rewriting
disabled.
`evaluate-chat` compares raw and history-contextualized queries with multi-hop
disabled. Both use the same DuckDB index and report summary metrics, latency
deltas, and per-case answers and retrieval diagnostics.

### Metadata filters, cache, and reranking

All three retrieval upgrades are feature-gated so existing benchmark baselines
remain comparable:

```bash
RAG_METADATA_FILTER_ENABLED=true \
RAG_DEFAULT_MIN_QUERY_QUALITY=0.75 \
uv run duckdb-knowledge-base ask "What are the key findings?"

RAG_CACHE_ENABLED=true \
uv run duckdb-knowledge-base ask "What are the key findings?"

uv run duckdb-knowledge-base cache clear
uv run duckdb-knowledge-base ask "What are the key findings?" --no-cache
```

The semantic cache is keyed by query embedding, corpus version, answer model,
retrieval configuration, top-K, and active metadata filter. Cache entries are
invalidated when indexed document hashes or eligibility metadata change.

The optional ONNX reranker uses `fastembed` and loads its model on the first
enabled request:

```bash
uv sync --extra rerank
RAG_RERANK_ENABLED=true \
RAG_RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 \
uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json \
  --output benchmarks/rerank-candidate.json
```

Docker installs the `rerank` extra. Streamlit exposes document-type,
inactive-source, and cache-bypass controls when their feature flags are
enabled. Keep `RAG_RRF_MIN_SCORE=0` and `RAG_RERANK_MIN_SCORE` empty until
evaluation evidence establishes useful thresholds for the corpus.

### Extraction backends and Markdown buffers

The application supports two PDF extraction backends, and they do not produce
the same text:

| Backend | Platform | Output |
| --- | --- | --- |
| Docling | Docker / Linux | Clean Markdown with real headings, pipe tables, and code fences |
| PyMuPDF4LLM + Apple Vision OCR | Direct macOS | Clean Markdown with inferred headings, lists, and tables (via `pymupdf4llm.to_markdown()`), page-delimited with `## Page N` markers. Requires `pymupdf4llm` (`uv sync --active`). |

The `extract` command writes a reviewable Markdown buffer for every document.
Each backend keeps its own buffer directory, because the same source file
produces different text under each:

```bash
uv run duckdb-knowledge-base extract
```

```text
Backend: PyMuPDF4LLM + Apple Vision OCR (Darwin)
Buffer: data/markdown/pymupdf
Extracted: 2 | Skipped: 14 | Failed: 0
```

```text
data/markdown/
├── docling/     # written by the Docling backend
└── pymupdf/     # written by the PyMuPDF backend
```

`RAG_EXTRACT_BACKEND=auto` prefers Docling when it is importable and falls
back to PyMuPDF otherwise. Setting `RAG_EXTRACT_BACKEND=docling` explicitly
fails at startup when Docling is unavailable rather than silently writing a
differently shaped buffer under the same name.

An unchanged source is skipped: its recorded modification time still matches,
so the extractor is never called for it. Deleting a source removes its buffer
file and its bookkeeping row.

Set `RAG_MARKDOWN_BUFFER_ENABLED=true` to index from the buffer instead of
re-extracting. The buffer is then the unit a human can open in an editor,
correct, and re-index; a manual edit is picked up by the next buffer-enabled
`ingest`. Chain both stages in one command with:

```bash
RAG_MARKDOWN_BUFFER_ENABLED=true uv run duckdb-knowledge-base ingest --full
```

The `--full` flag runs extraction before indexing; it does not imply
buffer-enabled indexing. Incremental indexing skips unchanged sources by size
and mtime, or verifies SHA-256 with `--verify-hashes`. Use `--force` to
reprocess every discovered file, `--keep-missing` to retain indexed sources
whose files disappeared, and `status` to list document metadata.

### Profiling and A/B benchmarking

Both evaluation commands emit stage-level telemetry: per-stage latencies
(`query_embed_ms`, `vector_fts_ms`, `llm_generate_ms`), retrieval counters, the
DuckDB allocator footprint, the database file size, and the active
configuration. Each report is self-describing, so it records the models, top-K,
chunking settings, and feature flags that produced it.

Compare two reports with one command:

```bash
uv run duckdb-knowledge-base benchmark-diff \
  benchmarks/baseline.json benchmarks/candidate.json
```

It prints a Markdown delta table for quality, latency, and memory metrics.
Enable one optional feature at a time and diff each run against the baseline so
latency and memory shifts stay attributable to a single change.

### Golden retrieval corpus

The repository includes a local golden retrieval corpus under
`tests/fixtures/golden_corpus/`. This corpus uses the current PDFs in
`data/ingestion` rather than synthetic project-document replacements.

The manifest contains 25 single-hop/multi-hop questions in
`golden_questions.json`. Every question defines:

- expected source filenames;
- required evidence snippets;
- expected answer terms for existing smoke checks.

The local golden corpus is intended to measure source recall, snippet hit rate, mean
reciprocal rank, and retrieval latency after changing embeddings, chunking,
reciprocal-rank fusion, reranking, cache behavior, or GraphRAG. It does not
guarantee answer correctness: generated-answer terms are lexical smoke checks,
not unsupported-claim judgments.

The local corpus depends on the current ingestion folder and is therefore a
real-corpus benchmark, not a portable CI-only fixture. Keep the PDF set and
questions stable while comparing runs. Live model-generated answers should not
replace the source/snippet ground truth.

The corpus is grounded in [Architecture and usage documentation](docs/index.md).
The full design and remaining retrieval-only/CI milestones are documented in
[Plan 11](docs/plans/11-golden-corpus-and-ci-regression-plan.md).

The same conversation history is available in the Streamlit interface. Sessions
are stored in the configured DuckDB database and recent complete turn pairs are
bounded by `RAG_HISTORY_TURNS`.

Conversation history helps the answer model interpret follow-up messages. By
default, initial retrieval uses only the latest question; set
`RAG_REWRITE_ENABLED=true` to experiment with contextualizing chat questions
before retrieval. Optional multi-hop retrieval can independently issue one
history-informed follow-up search when it detects missing evidence. See the
[Multi-Hop Retrieval Usage](docs/multi-hop-usage.md) guide for details.

DuckDB creates a persistent cosine HNSW index for vector candidates and uses
DuckDB FTS/BM25 for keyword candidates. HNSW persistence is experimental in
DuckDB. Set a memory ceiling appropriate for your machine, for example
`DUCKDB_MEMORY_LIMIT=24GB docker compose run --rm rag ingest` on a system with
sufficient RAM. The default is `4GB`.

## Configuration

| Environment variable | Default | Description |
| --- | --- | --- |
| `RAG_DB_PATH` | `rag.duckdb` | DuckDB database path |
| `RAG_INGEST_DIR` | `data/ingestion` | Default folder for ingestion |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:3b` | Ollama chat model |
| `EMBEDDING_DIMENSIONS` | `768` | Embedding vector dimensions |
| `DUCKDB_MEMORY_LIMIT` | `4GB` | DuckDB memory limit |
| `OLLAMA_NUM_CTX` | `4096` | Ollama context length |
| `OLLAMA_NUM_PREDICT` | `512` | Maximum generated tokens |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama URL for direct local runs |
| `OLLAMA_HOST_DOCKER` | `http://host.docker.internal:11434` | Ollama URL from Compose |
| `RAG_HISTORY_TURNS` | `4` | Recent conversation turn pairs supplied to chat stages |
| `RAG_REWRITE_ENABLED` | `false` | Contextualize chat follow-up queries before initial retrieval |
| `RAG_REWRITE_MAX_CHARS` | `256` | Maximum accepted standalone-query length |
| `RAG_REWRITE_MAX_TOKENS` | `128` | Rewrite model response token budget |
| `RAG_TOP_K` | `6` | Default number of retrieved passages |
| `RAG_TOP_K_OPTIONS` | `3,4,5,6,8,10` | Streamlit retrieval passage choices |
| `RAG_CHUNK_SIZE` | `1000` | Characters per text chunk |
| `RAG_CHUNK_OVERLAP` | `150` | Characters overlapping adjacent chunks |
| `RAG_EMBEDDING_BATCH_SIZE` | `64` | Ollama document embedding batch size |
| `RAG_MARKDOWN_DIR` | `data/markdown` | Root directory for the reviewable Markdown extraction buffers |
| `RAG_EXTRACT_BACKEND` | `auto` | Extraction backend: `auto`, `docling`, or `pymupdf` |
| `RAG_MARKDOWN_BUFFER_ENABLED` | `false` | Index from the Markdown buffer instead of re-extracting |
| `RAG_AGENT_MODE` | `heuristic` | Record per-document profile/geometry metadata: `heuristic` or `llm`; geometry is not applied to current flat chunks |
| `RAG_QUALITY_GATE_ENABLED` | `false` | Quarantine documents whose always-computed quality score is too low |
| `RAG_QUALITY_GATE_MIN_SCORE` | `0.75` | Minimum quality score for a document to be indexed |
| `RAG_RETRIEVAL_CANDIDATE_MULTIPLIER` | `4` | Candidate pool multiplier for hybrid retrieval |
| `RAG_PROMPT_MIN_CHARS` | `512` | Minimum prompt context character budget |
| `RAG_PROMPT_CHARS_PER_TOKEN` | `4` | Approximate prompt character budget per token |
| `RAG_WEB_HOST` | `127.0.0.1` | Host address that exposes Streamlit |
| `RAG_WEB_PORT` | `8501` | Streamlit host and container port |
| `RAG_MULTI_HOP_ENABLED` | `false` | Enable at most one evidence-gap follow-up retrieval |
| `RAG_MAX_HOPS` | `1` | Maximum retrieval rounds; allowed values are `1` or `2` |
| `RAG_FOLLOW_UP_MAX_CHARS` | `256` | Maximum follow-up query length |

See [Multi-Hop Retrieval Usage](docs/multi-hop-usage.md) for enablement,
runtime flow, stop rules, live evaluation, and activation criteria.

Changing the embedding model or dimensions for an existing database requires
rebuilding the database with a matching schema and embeddings.
See [Embedding and Retrieval Strategy](docs/embedding-strategy.md) for chunking,
task-prefix, batching, hybrid retrieval, and reindexing details.

The application fails clearly if it detects incompatible embedding metadata.
For an offline rebuild, back up the current database and then reindex:

```bash
uv run duckdb-knowledge-base rebuild --yes
uv run duckdb-knowledge-base ingest
```

With Docker, use the service form:

```bash
docker compose run --rm rag rebuild --yes
docker compose run --rm rag ingest
```

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Documentation

See the [documentation index](docs/index.md) for architecture, plans, and the
project roadmap.
