# Project Roadmap

This roadmap records completed project-review work and the next implementation
priorities. It prioritizes correctness and evidence quality before increasing
complexity or enabling optional model-call features. There are no calendar
dates; each phase starts when its prerequisites and exit criteria are met.

Measurement is a first-class phase: profiling, telemetry, and A/B comparison
tooling are delivered before the feature upgrades that they are used to judge.

## Implementation status

### Delivered foundations

The following baseline capabilities are implemented:

- stale-source chunk reconciliation;
- transactional source and folder chunk replacement;
- chunk-level provenance;
- fixed retrieval and Ollama-failure tests;
- narrow protocols for retrieval, embedding, extraction, and answer generation;
- shared DuckDB connections for single-operation entry points;
- a single batched Ollama document-embedding adapter with Nomic task prefixes;
- staged full-folder chunk replacement and source deletion;
- hybrid vector/BM25 retrieval with weighted normalized scoring and named chunk
  results;
- character-budgeted answer prompts;
- persisted conversation sessions, bounded history, and CLI/Streamlit chat;
- environment-driven chunking, retrieval, prompt, history, and web settings;
- UTF-8 plain-text, Markdown, and DOCX ingestion;
- opt-in chat query contextualization and evidence-gap second-hop retrieval,
  both disabled by default;
- separate `evaluate-chat` and `evaluate-multi-hop` commands;
- stage-level telemetry, footprint capture, self-describing reports, and
  `benchmark-diff`.

### Partially delivered foundations

The following extraction and retrieval foundations exist, but their full plans
are not complete:

- an `extract` CLI subcommand and `ingest --full` extraction-before-indexing
  chain;
- per-backend Markdown buffer directories selected by `RAG_EXTRACT_BACKEND`
  (`auto`, `docling`, `pymupdf`) and mtime-based extraction skipping;
- an `extracted_documents` table keyed by `(source, backend)`;
- deterministic Markdown cleanup and backend-specific buffer bookkeeping;
- structural block parsing and header-preserving Markdown table-splitting
  primitives;
- a deterministic heuristic profiler and optional LLM profiler that record
  profile names, rationale, and geometry metadata (the geometry is not applied
  to current chunks);
- deterministic Markdown quality scoring on every staged indexing run, with
  opt-in quarantine as `review_status='NEEDS_REVIEW'`;
- `extract_ms`, `profile_ms`, and `quality_gate_ms` telemetry stages;
- an `indexed_documents` schema containing hash, mtime, chunk, backend,
  profile, and selected governance columns;
- ingestion consolidation onto `DocumentEmbedder.embed_documents()`.

The following current boundaries must not be represented as completed behavior:

- incremental classification, unchanged fast paths, `status`, force, hash
  verification, missing-source retention, and SHA-256 metadata are implemented;
- `ingest --full` only reads its buffers when
  `RAG_MARKDOWN_BUFFER_ENABLED=true`;
- `indexed_documents` metadata is reconciled for deleted sources, but the
  per-document metadata write is not yet fully atomic with folder replacement;
- quarantine sets `is_active=FALSE` and retrieval excludes inactive sources;
- OCR configuration and scanned-page/image routing are implemented across
  macOS Apple Vision and Ollama-vision fallback paths;
- structural chunking, active profile geometry, metadata filtering, contextual
  summaries, and read-only diagnostics remain pending.

### Remaining correctness and efficiency work

- incremental indexing classification and concurrent-change protection are implemented;
  benchmark unchanged re-ingest latency and fully exercise deletion synchronization;
- embedding adapter tests for empty input, exact/overflow batch boundaries, and
  malformed provider results;
- deterministic reciprocal-rank fusion is implemented; a data-backed relevance threshold remains pending;
- source-eligibility metadata filtering and trustworthy `is_active` lifecycle
  support is implemented behind `RAG_METADATA_FILTER_ENABLED`;
- DuckDB semantic query caching is implemented behind `RAG_CACHE_ENABLED`;
- lazy local ONNX cross-encoder reranking is implemented behind
  `RAG_RERANK_ENABLED`;
- answer streaming and Streamlit incremental rendering;
- read-only `stats`/`doctor` diagnostics and the extraction/quality audit view;
- preserve and benchmark scanned-PDF and Docker-image extraction quality;
- expansion of the evaluation corpus with representative, source-verified
  questions and manual evidence review;
- measured activation of optional retrieval stages and ranking changes.

Plans are numbered `NN-<name>-plan.md`. The number is the file's position in
the documentation hierarchy, not the delivery order.

**Completed plans** (kept as the historical record):

- [Plan 01: Whole-project review](./plans/01-whole-project-review-plan.md)
- [Plan 02: Multi-turn chat and multi-hop RAG](./plans/02-multi-hop-chat-plan.md)
- [Plan 03: Profiling and A/B benchmarking](./plans/03-profiling-and-benchmarking-plan.md)

**Partially delivered plans:**

| Plan | Delivered | Still pending |
| :--- | :--- | :--- |
| [04](./plans/04-efficiency-plan.md) — efficiency upgrades | Consolidated document-embedding adapter, incremental unchanged-source fast path, embedding boundary validation, deterministic RRF | Relevance threshold, streaming, diagnostics |
| [05](./plans/05-incremental-sha256-ingestion-plan.md) — incremental ingestion | Classification, hash/mtime skipping, force/verify-hashes/keep-missing, deletion sync, `status` summary, atomic chunk/metadata replacement | Benchmark evidence |
| [06](./plans/06-semantic-query-cache-plan.md) — semantic query cache | Corpus-version invalidation, semantic lookup, LRU cap, filter/config isolation, CLI/UI controls | Measured activation |
| [07](./plans/07-onnx-cross-encoder-reranking-plan.md) — ONNX reranking | Lazy `fastembed` reranker, broad candidate retrieval, score threshold, telemetry and offline tests | Model-quality and latency evidence |
| [12](./plans/12-structure-aware-chunker-plan.md) — structure-aware chunker | `StructuralBlock`, heading/table helpers, and table splitting | Strategy setting, ingestion integration, metadata columns, measured rollout |
| [14](./plans/14-markdown-buffer-profiler-audit-plan.md) — buffer/profiler/audit | Per-backend buffers, extraction bookkeeping, cleanup, profiler metadata, telemetry, OCR/vision routing, Audit & Quality tab with chunk/extraction metrics | `ingestion_ms`, strategy metadata, chunker integration, benchmarks |
| [15](./plans/15-metadata-contextual-quality-gate-plan.md) — metadata/quality | Governance columns, deterministic quarantine, trustworthy `is_active`, quarantine reasons, extraction-quality audit, re-ingestion action | Metadata filtering UI, contextual summaries, benchmarks |

**Planned work by contributing phase:**

1. Finish correctness closeout: plan 04 embedding tests and the extraction gaps
   listed above.
2. Deliver true incremental ingestion: plan 04 Phase 1 plus plan 05, while
   reconciling the plan 14 buffer lifecycle.
3. Improve retrieval evidence: plan 04 RRF and plan 15 metadata filtering are
   implemented and remain feature-gated pending benchmark comparison.
4. Evaluate plan 06's semantic cache and plan 07's reranker against the
   filtered corpus baseline; both implementations are complete and disabled by
   default.
5. Integrate structure and context: plan 12, plan 08, plan 14 §11.5, and plan
   15's optional summaries.
6. Add streaming, audit, and diagnostics: plan 04 Phase 4, plan 14 §11.6, and
   plan 13.
7. Add external surfaces and advanced retrieval: plan 09, then plan 10.
8. Automate retrieval regression evidence with plan 11. The local real-corpus
   manifest and 25-case question fixture are delivered; retrieval-only CI,
   baseline capture, and the automated portable gate remain pending before
   ranking activation.

Plan 15 must remain before plans 06 and 07 in effective delivery order: the
cache key and rerank comparisons must account for the active source-eligibility
filter. Plan 12 provides the splitter primitives consumed by plans 08 and 14,
but each plan remains independently milestone-gated.

Plan 03's core tooling is complete; later plan 14 and plan 15 settings/stages
must still be added to its configuration snapshots as those plans are
completed. Plans 01 and 02 are likewise historical records, not claims that
every later capability is enabled or quality-gated.

For detailed review scope, see [plan 01](./plans/01-whole-project-review-plan.md).
For multi-turn chat implementation details, see
[plan 02](./plans/02-multi-hop-chat-plan.md).
For efficiency sequencing and implementation checks, see
[plan 04](./plans/04-efficiency-plan.md).
For the A/B comparison workflow and per-upgrade latency and memory guardrails,
see [plan 03](./plans/03-profiling-and-benchmarking-plan.md).
For the golden corpus and automated regression gate, see
[plan 11](./plans/11-golden-corpus-and-ci-regression-plan.md).
For structure-aware splitting, see
[plan 12](./plans/12-structure-aware-chunker-plan.md).
For the Markdown extraction buffer, the profiling agent, and the retrieval
audit, see [plan 14](./plans/14-markdown-buffer-profiler-audit-plan.md).
For source eligibility filtering, the upstream quality gate, and contextual
summaries, see
[plan 15](./plans/15-metadata-contextual-quality-gate-plan.md).
For backup, diagnostics, and compaction, see
[plan 13](./plans/13-backup-doctor-compaction-plan.md).

## Phase 0: establish the baseline

- Run tests, lint, formatting, and the documented local/Docker workflows.
- Confirm supported operating systems and dependency installation paths.
- Maintain the fixed retrieval evaluation set using the current single-turn
  flow.
- Record baseline answer quality, source relevance, ingestion time, and errors.
- Record the baseline for full-folder reindexing before incremental indexing.

**Exit:** current behavior and supported runtime matrix are documented, and
baseline checks are repeatable.

## Phase 1: instrument ingestion and retrieval

- Add a stage-level telemetry collector with consistent stage names for
  ingestion (`parse`, `chunk`, `embed`, `duckdb_write`) and retrieval
  (`cache_lookup`, `query_embed`, `vector_fts`, `rerank`, `llm_generate`).
- Capture DuckDB memory usage and database-file size per run.
- Emit telemetry and active feature-flag metadata in the `evaluate-multi-hop`
  and `evaluate-chat` JSON reports so each artifact is self-describing.
- Add a `benchmark-diff` command that compares two evaluation reports and
  prints a Markdown delta table for score, latency, and memory metrics.
- Record a clean baseline report with all optional features disabled and a
  pinned chat model, temperature, and top-k setting.
- Follow [plan 03](./plans/03-profiling-and-benchmarking-plan.md); this phase
  must land before the feature upgrades that it measures.

The guardrails below are the acceptance budget for each later upgrade. Compare
each candidate run against the Phase 1 baseline with `benchmark-diff`, and keep
an upgrade only when it meets its latency, memory, and quality budget.

| Upgrade | Latency budget | Memory or disk budget | Quality gate |
| :--- | :--- | :--- | :--- |
| Incremental SHA-256 ingestion | Over 90% less work on unchanged re-ingest | No net growth for unchanged files | Full chunk and document row parity |
| Semantic query cache | Under 50 ms total latency on cache hits | Under 50 MB extra index size | No false-positive answers at the similarity threshold |
| ONNX cross-encoder reranking | Rerank stage under 250 ms for 24 candidates | Under 350 MB resident memory overhead | Positive delta on mean score or Recall@6 |
| Parent-child chunking | Query embedding time unchanged | Under 1.5x database file size | Fewer truncated multi-sentence answers |
| GraphRAG | Graph traversal under 100 ms | Total memory below `DUCKDB_MEMORY_LIMIT` | Positive delta on multi-hop corpus accuracy |

**Exit:** ingestion and retrieval runs emit stage timings and footprint data,
two evaluation reports can be compared with one command, and a recorded
baseline exists for the fixed corpus.

## Phase 2: harden ingestion correctness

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

## Phase 3: incrementally ingest unchanged files

- Add SHA-256 and file metadata tracking for successfully indexed sources.
- Classify supported files as unchanged, new, modified, or deleted.
- Skip extractor and embedder calls for unchanged files.
- Remove stale chunks and metadata for deleted or modified sources.
- Rebuild HNSW and FTS only when changed files require it.
- Detect file changes that occur during extraction or replacement.
- Follow [plan 05](./plans/05-incremental-sha256-ingestion-plan.md), keeping
  chunk and source replacement atomic.
- Follow [plan 14](./plans/14-markdown-buffer-profiler-audit-plan.md) for the
  reviewable Markdown extraction buffer, the per-document chunk geometry, and
  the read-only retrieval audit.
- Measure the re-ingest path against the Phase 1 baseline and confirm the
  unchanged-file latency and footprint budget.

**Exit:** repeated ingestion performs no extraction, embedding, or index rebuild
work; modified and deleted files change only their own source state.

## Phase 4: harden batched embeddings

- Consolidate ingestion onto `DocumentEmbedder.embed_documents()`.
- Retain one Ollama adapter for document batching and dimension validation.
- Test empty input, exact batch boundaries, one-over boundaries, and malformed
  provider results.
- Keep Nomic task prefixes and model/dimension metadata compatibility checks.

**Exit:** document and query embedding use consistent protocols and all batching
behavior is covered with offline fakes.

## Phase 5: improve retrieval evidence

- Replace the weighted normalized hybrid score with reciprocal-rank fusion.
- Deduplicate by stable chunk ID and preserve vector-only or keyword-only
  matches.
- Evaluate RRF with the fixed corpus before adding a relevance threshold.
- Compare the RRF run against the Phase 1 baseline with `benchmark-diff` and
  keep the change only when grounding does not regress.
- Keep context assembly and truncation centralized in the RAG pipeline.
- Account for system text, history, question, context, and generated output
  tokens within `OLLAMA_NUM_CTX`.
- Preserve page/section metadata only when extraction provides reliable values.
- Complete the RRF and prompt-budget prerequisites in the
  [efficiency plan](./plans/04-efficiency-plan.md) before adding ranking stages.
- Follow [plan 15](./plans/15-metadata-contextual-quality-gate-plan.md) for
  source eligibility filtering and the upstream quality gate, keeping the
  filter behind the Phase 1 baseline until it is measured.
- Confirm that a filtered query still returns `top_k` results: DuckDB's HNSW
  applies the filter after the index scan, so a filtered search can return
  fewer rows than the limit.

**Exit:** retrieval changes improve or preserve answer grounding and source
relevance; added complexity has measured value.

## Phase 6: add a semantic query cache

- Add a bounded semantic cache for stateless questions and standalone rewritten
  chat queries; do not cache follow-up questions that depend on chat history.
- Invalidate entries when indexed content, model, retrieval configuration, or
  chunking strategy changes; validate the corpus-version design against
  incremental ingestion.
- Keep cache behavior observable and bypassable, and compare quality and
  latency with caching off and on.
- Follow [plan 06](./plans/06-semantic-query-cache-plan.md).
- Confirm the cache-hit latency budget and that no stale or semantically
  mismatched answer is served.

**Exit:** cache hits never serve stale answers or citations, and measured
latency improvements justify enabling the feature.

## Phase 7: evaluate local cross-encoder reranking

- Add an optional CPU-friendly ONNX cross-encoder after hybrid candidate
  retrieval and evaluated RRF.
- Keep the feature disabled by default until the fixed corpus shows improved
  precision or grounding at acceptable latency and resource cost.
- Test deterministically with a fake reranker; benchmark actual model loading
  and scoring separately.
- Follow [plan 07](./plans/07-onnx-cross-encoder-reranking-plan.md).
- Confirm the rerank-stage latency and resident-memory budget, and keep the
  feature disabled when the quality delta is not positive.

**Exit:** reranking improves or preserves answer evidence quality within the
measured latency and resource budget.

## Phase 8: add parent-child contextual chunking

- Replace flat chunks with small search children mapped to bounded parent
  context units; preserve reliable document, section, and page context.
- Prefer structural boundaries for Markdown, DOCX, PDF, and other supported
  inputs, while retaining a tested flat strategy for comparison.
- Treat the storage/index change as a migration: record the active strategy,
  require a safe rebuild when it changes, and preserve source/chunk provenance.
- Compare both strategies on retrieval quality, answer grounding, and latency.
- Follow [plan 08](./plans/08-parent-child-contextual-chunking-plan.md).
- Apply the structure-aware splitting rules in
  [plan 12](./plans/12-structure-aware-chunker-plan.md) when selecting
  structural boundaries.
- Supply the per-document chunk geometry from
  [plan 14](./plans/14-markdown-buffer-profiler-audit-plan.md), keeping the
  heuristic profiling mode deterministic.
- Add the optional local contextual summaries from
  [plan 15](./plans/15-metadata-contextual-quality-gate-plan.md), measured
  with `benchmark-diff` and off by default.
- Confirm the database-size and query-embedding budgets, and keep the flat
  strategy when the parent-child strategy does not improve the corpus.

**Exit:** the parent-child strategy improves retrieval and answer context on
the evaluation corpus without losing provenance or breaking rebuild behavior.

## Phase 9: deliver conversation-aware single-hop chat

- Persist bounded recent history through the dedicated conversation store.
- Use shared `ChatService` behavior for CLI and Streamlit.
- Keep `ask()` stateless and backward compatible.
- Enforce prompt context limits and preserve source snapshots with answers.

**Exit:** sessions persist across reruns/restarts, tests pass, and the
single-hop conversation flow does not regress groundedness or overflow context.

## Phase 10: stream answers and add diagnostics

- Add narrow Ollama answer-streaming protocols and fake-provider tests.
- Stream answers in Streamlit only after retrieval finishes.
- Persist the answer and sources only after a successful stream completes.
- Add read-only `stats` and `doctor` diagnostics without initializing or
  rebuilding database indexes.
- Document direct-host and Docker-host resolution consistently.
- Follow [plan 13](./plans/13-backup-doctor-compaction-plan.md) for the
  `doctor` command and the surrounding backup, restore, and compaction
  operations.
- Follow [plan 14](./plans/14-markdown-buffer-profiler-audit-plan.md) for the
  read-only audit view of extraction, profiling, and retrieval decisions,
  sharing one read-only database entry point with `doctor`.

**Exit:** streaming is observable and testable, and operators can diagnose
index and Ollama state without modifying the database.

## Phase 11: expand MCP tools and citation UX

- Expose focused search, answer, document-listing, chunk-inspection, and note
  ingestion tools through the local MCP server.
- Add persistent structured citations and surrounding-context inspection to
  Streamlit.
- Keep writes constrained to the configured notes location and preserve
  source-level ingestion semantics.
- Follow [plan 09](./plans/09-mcp-server-and-streamlit-ux-plan.md).

**Exit:** MCP tools return validated, provenance-rich results, and the UI
exposes reliable citations without duplicating retrieval logic.

## Phase 12: evaluate rewriting and a second retrieval hop

- Evaluate `RAG_REWRITE_ENABLED` with `evaluate-chat`, which isolates query
  contextualization from second-hop behavior.
- Evaluate `RAG_MULTI_HOP_ENABLED` with `evaluate-multi-hop`, which keeps
  rewriting disabled to isolate the second-hop effect.
- Keep both optional stages disabled by default until the expanded corpus
  demonstrates a quality benefit at acceptable latency.
- Review per-case answers and evidence; automatic answer-term matching is only
  a lexical smoke check, not an unsupported-claim judge.
- Compare the rewritten and second-hop runs against the Phase 1 baseline with
  `benchmark-diff` before keeping either stage enabled.

**Exit:** each enabled capability meets quality and stopping-rule gates; remove
or keep disabled any capability that fails them.

## Phase 13: evaluate gated GraphRAG

GraphRAG is proposed work, not an implemented capability. Keep it disabled by
default and do not make standard ingestion or retrieval depend on it.

- Validate `duckpgq` availability and supported DuckDB/Docker behavior before
  committing to the property-graph design or adding runtime dependencies.
  `duckpgq` is a community extension that requires
  `INSTALL duckpgq FROM community`, `LOAD duckpgq`, and
  `SET active_grammar_extensions = ['duckpgq']`; it is not published for
  `osx_amd64` (Intel macOS), so the Docker path or the CTE traversal fallback
  is required there.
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
- Follow [plan 10](./plans/10-graphrag-implementation-plan.md); it depends on
  stable source lifecycle handling and the evaluated RRF retrieval path.
- Confirm the graph-traversal latency budget and total memory use, and compare
  all three configurations with `benchmark-diff` against the Phase 1 baseline.

**Exit:** the extension and lifecycle behavior are reliable, graph evidence
retains valid chunk provenance, and evaluation shows a measurable quality
benefit at acceptable cost. Otherwise keep GraphRAG disabled or defer it.

## Phase 14: polish and maintain

- Add session selection or lifecycle controls only when usage requires them.
- Optimize measured bottlenecks rather than speculative ones.
- Keep README, architecture, configuration examples, and CLI help consistent.
- Repeat the evaluation suite after changes to models, embeddings, chunking, or
  ranking, and refresh the recorded baseline when the measurement setup
  changes.
- Keep the Phase 1 baseline and benchmark artifacts current so later
  comparisons stay meaningful.
- Follow [plan 11](./plans/11-golden-corpus-and-ci-regression-plan.md) to turn
  the manual comparison workflow into an automated regression gate.

**Exit:** user-facing behavior and operational expectations are documented and
remain verifiable.
