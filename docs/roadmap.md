# Project Roadmap

This roadmap records completed project-review work and the next implementation
priorities. It prioritizes correctness and evidence quality before increasing
complexity or enabling optional model-call features. There are no calendar
dates; each phase starts when its prerequisites and exit criteria are met.

## Implementation status

The following MVP and review work is implemented:

- stale-source reconciliation;
- transactional source replacement;
- chunk-level provenance;
- fixed retrieval and Ollama-failure tests;
- narrow SOLID protocols for retrieval, embedding, extraction, and answer
  generation;
- shared DuckDB connections for single-operation entry points;
- batched Ollama document embeddings with Nomic task prefixes;
- staged full-folder replacement and source deletion;
- hybrid vector/BM25 retrieval and named chunk search results;
- character-budgeted answer prompts;
- persisted single-hop chat sessions through `ConversationStore`;
- CLI and Streamlit chat session entry points;
- environment-driven chunking, retrieval, prompt, history, and web settings;
- UTF-8 plain-text and Markdown ingestion;
- DOCX paragraph and table ingestion;
- opt-in chat query contextualization, disabled by default;
- feature-gated evidence-gap second-hop retrieval, disabled by default;
- separate evaluation commands for chat contextualization and second-hop retrieval.

The following efficiency work remains:

- incremental ingestion metadata and skipped extraction/embedding for unchanged
  files;
- removal of duplicate embedding fallback paths;
- deterministic reciprocal-rank fusion and a data-backed relevance threshold;
- Ollama answer streaming and Streamlit incremental rendering;
- read-only `stats` and `doctor` diagnostics.

The following measurement work also remains:

- broaden the evaluation corpus with representative, source-verified questions;
- manually review per-case answers and evidence for unsupported claims;
- establish quality and latency gates before enabling optional retrieval stages
  or ranking changes in normal use;
- evaluate any GraphRAG implementation against the existing hybrid and iterative
  multi-hop baselines before enabling it.

The numbered implementation plans define the proposed sequence:

1. [Incremental SHA-256 ingestion and deletion sync](./plans/01-incremental-sha256-ingestion-plan.md)
2. [Semantic query cache](./plans/02-semantic-query-cache-plan.md)
3. [Local ONNX cross-encoder reranking](./plans/03-onnx-cross-encoder-reranking-plan.md)
4. [Parent-child contextual chunking](./plans/04-parent-child-contextual-chunking-plan.md)
5. [MCP server and Streamlit citation UX](./plans/05-mcp-server-and-streamlit-ux-plan.md)
6. [GraphRAG implementation](./plans/06-graphrag-implementation-plan.md)

For detailed review scope, see the [whole-project review plan](./plans/whole-project-review-plan.md).
For multi-turn chat implementation details, see the
[multi-hop chat plan](./plans/multi-hop-chat-plan.md).
For efficiency sequencing and implementation checks, see the
[efficiency plan](./plans/efficiency-plan.md).

## Phase 0: establish the baseline

- Run tests, lint, formatting, and the documented local/Docker workflows.
- Confirm supported operating systems and dependency installation paths.
- Maintain the fixed retrieval evaluation set using the current single-turn
  flow.
- Record baseline answer quality, source relevance, ingestion time, and errors.
- Record the baseline for full-folder reindexing before incremental indexing.

**Exit:** current behavior and supported runtime matrix are documented, and
baseline checks are repeatable.

## Phase 1: harden ingestion correctness

- Verify the existing staged replacement behavior under extraction, embedding,
  FTS, and HNSW failures.
- Preserve failed-source chunks and make no index rebuild claim for an
  unsuccessful ingestion run.
- Ensure dependency declarations and user-facing setup instructions agree for
  supported platforms.
- Validate uploaded-file limits and report failures by source.
- Clarify and enforce the documented sequential-use policy for DuckDB writers.
- Test interrupted source replacement and rolled-back transactions against a
  temporary database.

**Exit:** failure cases are explicit, recoverable, and covered by tests.

## Phase 2: incrementally ingest unchanged files

- Add SHA-256 and file metadata tracking for successfully indexed sources.
- Classify supported files as unchanged, new, modified, or deleted.
- Skip extractor and embedder calls for unchanged files.
- Remove stale chunks and metadata for deleted or modified sources.
- Rebuild HNSW and FTS only when changed files require it.
- Detect file changes that occur during extraction or replacement.
- Follow [plan 01](./plans/01-incremental-sha256-ingestion-plan.md), keeping
  chunk and source replacement atomic.

**Exit:** repeated ingestion performs no extraction, embedding, or index rebuild
work; modified and deleted files change only their own source state.

## Phase 3: harden batched embeddings

- Consolidate ingestion onto `DocumentEmbedder.embed_documents()`.
- Retain one Ollama adapter for document batching and dimension validation.
- Test empty input, exact batch boundaries, one-over boundaries, and malformed
  provider results.
- Keep Nomic task prefixes and model/dimension metadata compatibility checks.

**Exit:** document and query embedding use consistent protocols and all batching
behavior is covered with offline fakes.

## Phase 4: improve retrieval evidence

- Replace the weighted normalized hybrid score with reciprocal-rank fusion.
- Deduplicate by stable chunk ID and preserve vector-only or keyword-only
  matches.
- Evaluate RRF with the fixed corpus before adding a relevance threshold.
- Keep context assembly and truncation centralized in the RAG pipeline.
- Account for system text, history, question, context, and generated output
  tokens within `OLLAMA_NUM_CTX`.
- Preserve page/section metadata only when extraction provides reliable values.
- Complete the RRF and prompt-budget prerequisites in the
  [efficiency plan](./plans/efficiency-plan.md) before adding ranking stages.

**Exit:** retrieval changes improve or preserve answer grounding and source
relevance; added complexity has measured value.

## Phase 5: add a semantic query cache

- Add a bounded semantic cache for stateless questions and standalone rewritten
  chat queries; do not cache follow-up questions that depend on chat history.
- Invalidate entries when indexed content, model, retrieval configuration, or
  chunking strategy changes; validate the corpus-version design against
  incremental ingestion.
- Keep cache behavior observable and bypassable, and compare quality and
  latency with caching off and on.
- Follow [plan 02](./plans/02-semantic-query-cache-plan.md).

**Exit:** cache hits never serve stale answers or citations, and measured
latency improvements justify enabling the feature.

## Phase 6: evaluate local cross-encoder reranking

- Add an optional CPU-friendly ONNX cross-encoder after hybrid candidate
  retrieval and evaluated RRF.
- Keep the feature disabled by default until the fixed corpus shows improved
  precision or grounding at acceptable latency and resource cost.
- Test deterministically with a fake reranker; benchmark actual model loading
  and scoring separately.
- Follow [plan 03](./plans/03-onnx-cross-encoder-reranking-plan.md).

**Exit:** reranking improves or preserves answer evidence quality within the
measured latency and resource budget.

## Phase 7: add parent-child contextual chunking

- Replace flat chunks with small search children mapped to bounded parent
  context units; preserve reliable document, section, and page context.
- Prefer structural boundaries for Markdown, DOCX, PDF, and other supported
  inputs, while retaining a tested flat strategy for comparison.
- Treat the storage/index change as a migration: record the active strategy,
  require a safe rebuild when it changes, and preserve source/chunk provenance.
- Compare both strategies on retrieval quality, answer grounding, and latency.
- Follow [plan 04](./plans/04-parent-child-contextual-chunking-plan.md).

**Exit:** the parent-child strategy improves retrieval and answer context on
the evaluation corpus without losing provenance or breaking rebuild behavior.

## Phase 8: deliver conversation-aware single-hop chat

- Persist bounded recent history through the dedicated conversation store.
- Use shared `ChatService` behavior for CLI and Streamlit.
- Keep `ask()` stateless and backward compatible.
- Enforce prompt context limits and preserve source snapshots with answers.

**Exit:** sessions persist across reruns/restarts, tests pass, and the
single-hop conversation flow does not regress groundedness or overflow context.

## Phase 9: stream answers and add diagnostics

- Add narrow Ollama answer-streaming protocols and fake-provider tests.
- Stream answers in Streamlit only after retrieval finishes.
- Persist the answer and sources only after a successful stream completes.
- Add read-only `stats` and `doctor` diagnostics without initializing or
  rebuilding database indexes.
- Document direct-host and Docker-host resolution consistently.

**Exit:** streaming is observable and testable, and operators can diagnose
index and Ollama state without modifying the database.

## Phase 10: expand MCP tools and citation UX

- Expose focused search, answer, document-listing, chunk-inspection, and note
  ingestion tools through the local MCP server.
- Add persistent structured citations and surrounding-context inspection to
  Streamlit.
- Keep writes constrained to the configured notes location and preserve
  source-level ingestion semantics.
- Follow [plan 05](./plans/05-mcp-server-and-streamlit-ux-plan.md).

**Exit:** MCP tools return validated, provenance-rich results, and the UI
exposes reliable citations without duplicating retrieval logic.

## Phase 11: evaluate rewriting and a second retrieval hop

- Evaluate `RAG_REWRITE_ENABLED` with `evaluate-chat`, which isolates query
  contextualization from second-hop behavior.
- Evaluate `RAG_MULTI_HOP_ENABLED` with `evaluate-multi-hop`, which keeps
  rewriting disabled to isolate the second-hop effect.
- Keep both optional stages disabled by default until the expanded corpus
  demonstrates a quality benefit at acceptable latency.
- Review per-case answers and evidence; automatic answer-term matching is only
  a lexical smoke check, not an unsupported-claim judge.

**Exit:** each enabled capability meets quality and stopping-rule gates; remove
or keep disabled any capability that fails them.

## Phase 12: evaluate gated GraphRAG

GraphRAG is proposed work, not an implemented capability. Keep it disabled by
default and do not make standard ingestion or retrieval depend on it.

- Validate `duckpgq` availability and supported DuckDB/Docker behavior before
  committing to the property-graph design or adding runtime dependencies.
- Define graph entity and relationship storage with correct chunk-ID types,
  source provenance, and transactional replacement/deletion behavior.
- Add constrained structured extraction and entity resolution behind
  `RAG_GRAPH_ENABLED`; isolate per-chunk extraction failures so ordinary
  ingestion remains successful.
- Add bounded anchor lookup and graph traversal, then merge graph evidence with
  vector and BM25 candidates through the evaluated reciprocal-rank-fusion path.
- Keep graph facts and retrieved passages within the existing prompt budget;
  provide read-only graph inspection for debugging.
- Compare hybrid-only, iterative multi-hop, and GraphRAG configurations using
  the fixed corpus, including evidence quality, latency, extraction failures,
  and resource use.
- Follow [plan 06](./plans/06-graphrag-implementation-plan.md); it depends on
  stable source lifecycle handling and the evaluated RRF retrieval path.

**Exit:** the extension and lifecycle behavior are reliable, graph evidence
retains valid chunk provenance, and evaluation shows a measurable quality
benefit at acceptable cost. Otherwise keep GraphRAG disabled or defer it.

## Phase 13: polish and maintain

- Add session selection or lifecycle controls only when usage requires them.
- Optimize measured bottlenecks rather than speculative ones.
- Keep README, architecture, configuration examples, and CLI help consistent.
- Repeat the evaluation suite after changes to models, embeddings, chunking, or
  ranking.

**Exit:** user-facing behavior and operational expectations are documented and
remain verifiable.
