# Embedding and Retrieval Strategy

This document describes the current knowledge-base indexing and retrieval
strategy. Configuration names and defaults are listed in the
[README](../README.md) and [.env.example](../.env.example).

## Extraction and chunking

The default accepted formats are PDF, DOCX, Markdown, plain text, PNG, and
JPG. Docker uses Docling for PDFs where available; direct macOS ingestion uses
PyMuPDF4LLM for PDFs and Apple's Vision OCR for standalone images. Scanned PDF
pages and Docker PNG/JPG ingestion are currently unsupported end-to-end paths:
the normal routers do not send them to the appropriate OCR backend. Markdown and
text files are read as UTF-8, and DOCX paragraphs/tables are converted to text.

Extracted text is converted into passages with `chunk_text()`:

- `RAG_CHUNK_SIZE` controls characters per passage.
- `RAG_CHUNK_OVERLAP` controls overlap between adjacent passages.
- Empty passages are omitted.
- PDF extraction includes page headings when native page text or OCR is
  available.

Chunk boundaries are character-based rather than semantic. They are designed
to preserve adjacent context and keep Ollama embedding requests predictable.
`chunking.py` also contains structural block and table-splitting helpers used by
profiling and quality analysis; those helpers are not yet the active splitter,
and profiler geometry metadata is not applied to current chunks.

## Ollama embedding format

Ollama creates embeddings for both document passages and queries. The
application uses model-specific task prefixes when the configured model is
Nomic:

```text
document input: search_document: <passage>
query input:    search_query: <question>
```

The document and query prefixes are intentionally different. This keeps query
and document embeddings compatible with Nomic's retrieval training. Other
embedding model names receive unchanged text.

## Dimensions and database compatibility

The default Nomic model produces 768-dimensional vectors. The dimensions are
configured with `EMBEDDING_DIMENSIONS` and stored in the DuckDB `chunks`
table.

Changing an embedding model or embedding dimensions requires rebuilding the
database and regenerating every document passage. Existing chunks cannot be
mixed with embeddings produced by a different model or dimensions.

The application rejects:

- a query embedding with the wrong dimension;
- a document embedding count that differs from the number of inputs in that
  request;
- document embeddings with an unexpected dimension.

## Embedding batches

`RAG_EMBEDDING_BATCH_SIZE` controls how many document chunks are sent to Ollama
in each request. The default is 64.

Batches are used only as an Ollama request optimization. Source replacement
remains transactional: old chunks for one source are deleted and replacement
chunks are inserted together.

## Hybrid retrieval

Retrieval combines:

- DuckDB cosine HNSW vector candidates; and
- DuckDB FTS/BM25 keyword candidates.

`RAG_RETRIEVAL_CANDIDATE_MULTIPLIER` controls the candidate pool for each
retrieval method. It is applied as a multiple of `RAG_TOP_K` or the CLI/UI
requested top-k value.

The results are deduplicated by chunk ID, assigned a combined score, and
limited to the requested top-k passages. Source attribution is returned from
the final chunks rather than inferred from the database source set.

## Prompt context budget

Retrieved passages are converted into a context block. Conversation history,
fixed prompt instructions, and the question share the Ollama context ceiling
with retrieved evidence.

The prompt budget uses:

- `OLLAMA_NUM_CTX` for the model context ceiling;
- `OLLAMA_NUM_PREDICT` for reserved answer output;
- `RAG_PROMPT_MIN_CHARS` for the minimum context character floor;
- `RAG_PROMPT_CHARS_PER_TOKEN` for an approximate character-to-token estimate.

This is an application-level guard, not an exact tokenizer. Ollama failures
and dimension mismatches are reported without silently falling back to a
different model. The answer generator truncates retrieved evidence to the
estimated remaining budget but does not truncate the question or history.
`RAG_HISTORY_TURNS` limits history by turn-pair count, not character count, so
unusually long inputs can still exceed the model's actual context window.

## Evaluation and reindexing

Any embedding-model, dimension, chunk-size, overlap, or ranking change should
be followed by:

- a fixed retrieval evaluation corpus;
- Recall@K and MRR measurements;
- keyword-only, semantic-only, mixed, and unrelated query checks;
- source and chunk provenance verification;
- an Ollama and Docker smoke test.

The fixed evaluation gates are recorded in the
[whole-project review plan](./plans/01-whole-project-review-plan.md).

## Text encoding

Plain text and Markdown files are currently read explicitly as UTF-8.
Automatic encoding detection remains deferred. DOCX text is extracted through
the package-defined document XML representation.

## Optional chat retrieval stages

Chat query contextualization is disabled by default. When
`RAG_REWRITE_ENABLED=true` and a persisted chat turn has history, the
application may use that history to create a standalone initial search query.
The original user question remains the answer model's question. This stage does
not run for stateless `ask()` calls.

The separate evidence-gap second hop is also disabled by default and can be
enabled with `RAG_MULTI_HOP_ENABLED=true` and `RAG_MAX_HOPS=2`. It performs one
initial hybrid retrieval pass, asks for a strictly formatted evidence-gap
decision, and may execute at most one follow-up retrieval. The follow-up stops
if it is empty, oversized, duplicated, returns no unseen chunk, or would exceed
the prompt context budget.

Measure contextualization independently with:

```bash
uv run duckdb-knowledge-base evaluate-chat \
  --corpus docs/evaluations/multi-hop-corpus.json
```

Measure the second hop separately with:

```bash
uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json
```

See the [multi-hop retrieval usage guide](./multi-hop-usage.md) for runtime
behavior, evaluation limitations, and activation criteria.
