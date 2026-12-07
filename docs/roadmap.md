# Project Roadmap

This roadmap records completed project-review work and the next implementation
priorities. It prioritizes correctness and evidence quality before increasing
complexity or enabling optional model-call features. There are no calendar
dates; each phase starts when its prerequisites and exit criteria are met.

Measurement is a first-class phase: profiling, telemetry, and A/B comparison
tooling are delivered before the feature upgrades that they are used to judge.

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

The following extraction-stage work is implemented (plan 14, milestones 11.1 to
11.4):

- a `extract` CLI subcommand and an `ingest --full` chain that runs extraction
  before indexing;
- a reviewable Markdown buffer with one subdirectory per extraction backend
  (`data/markdown/docling/`, `data/markdown/pymupdf/`), selected by
  `RAG_EXTRACT_BACKEND` (`auto`, `docling`, `pymupdf`);
- strict backend resolution on the write path, so an explicitly requested
  backend fails loudly instead of writing a differently shaped buffer;
- per-document fallback from Docling to the native PyMuPDF path, so one bad
  file does not switch the backend for the whole corpus;
- an `extracted_documents` table keyed by `(source, backend)` recording the
  source and Markdown hashes, the source mtime, the table count, and the
  extraction duration;
- incremental extraction: an unchanged source is skipped by its recorded
  mtime, and an orphaned buffer is purged when its source disappears;
- Markdown cleanup that normalizes non-breaking spaces, merges tables split
  across a page boundary, and normalizes line endings;
- a deterministic per-document profiling agent (`heuristic` by default, `llm`
  opt-in) that classifies a document as `TABLE_CENTRIC`, `HIERARCHICAL`, or
  `DENSE_NARRATIVE` and records the profile and its rationale on
  `indexed_documents`;
- an upstream quality gate, disabled by default, that quarantines a document
  as `NEEDS_REVIEW` before it is chunked or embedded;
- the `extract_ms`, `profile_ms`, and `quality_gate_ms` ingestion telemetry
  stages.

The following retrieval-evidence work is implemented (plan 15, milestones 8.1
and 8.2):

- the `quality_score`, `is_active`, and `review_status` governance columns on
  `indexed_documents`, added additively so existing databases keep opening;
- the quality gate as a pure, deterministic text analysis with no model call
  and no network, so it is usable as a CI gate.

The following efficiency work remains:

- incremental ingestion metadata and skipped extraction/embedding for unchanged
  files;
- removal of duplicate embedding fallback paths;
- deterministic reciprocal-rank fusion and a data-backed relevance threshold;
- Ollama answer streaming and Streamlit incremental rendering;
- read-only `stats` and `doctor` diagnostics.

The following measurement work also remains:

- recorded per-upgrade latency and memory guardrails against the fixed corpus;
- broaden the evaluation corpus with representative, source-verified questions;
- manually review per-case answers and evidence for unsupported claims;
- establish quality and latency gates before enabling optional retrieval stages
  or ranking changes in normal use;
- evaluate any GraphRAG implementation against the existing hybrid and iterative
  multi-hop baselines before enabling it.

The following measurement work is implemented:

- stage-level telemetry for ingestion and retrieval, plus DuckDB memory and
  database-file footprint capture;
- a `benchmark-diff` command that compares two evaluation runs;
- self-describing evaluation reports that embed the active feature flags and
  models that produced them.

Plans are numbered `NN-<name>-plan.md`. The number is the file's position in
the documentation hierarchy, not the delivery order.

**Completed work** (kept as the historical record):

- [Plan 01: Whole-project review](./plans/01-whole-project-review-plan.md)
- [Plan 02: Multi-turn chat and multi-hop RAG](./plans/02-multi-hop-chat-plan.md)
- [Plan 03: Profiling and A/B benchmarking](./plans/03-profiling-and-benchmarking-plan.md)

**Pending work** (ordered by the roadmap phase each one first contributes to):

- [Plan 04: Efficiency upgrades](./plans/04-efficiency-plan.md)
- [Plan 05: Incremental SHA-256 ingestion and deletion sync](./plans/05-incremental-sha256-ingestion-plan.md)
- [Plan 14: Markdown buffer, profiling agent, and retrieval audit](./plans/14-markdown-buffer-profiler-audit-plan.md)
- [Plan 12: Structure-aware chunker](./plans/12-structure-aware-chunker-plan.md)
- [Plan 06: Semantic query cache](./plans/06-semantic-query-cache-plan.md)
- [Plan 07: Local ONNX cross-encoder reranking](./plans/07-onnx-cross-encoder-reranking-plan.md)
- [Plan 08: Parent-child contextual chunking](./plans/08-parent-child-contextual-chunking-plan.md)
- [Plan 15: Metadata filtering, contextual summaries, and quality gate](./plans/15-metadata-contextual-quality-gate-plan.md)
- [Plan 13: Backup, doctor, and compaction CLI](./plans/13-backup-doctor-compaction-plan.md)
- [Plan 09: MCP server and Streamlit citation UX](./plans/09-mcp-server-and-streamlit-ux-plan.md)
- [Plan 10: GraphRAG implementation](./plans/10-graphrag-implementation-plan.md)
- [Plan 11: Golden corpus and CI regression gate](./plans/11-golden-corpus-and-ci-regression-plan.md)

Plan 03 is delivered first among the pending plans even though it is numbered
ahead of the rest of them: it supplies the telemetry, baseline artifacts, and
comparison tooling that every other plan is measured against.

The numbering is the file's position in the documentation hierarchy, not the
delivery order. Plans 11 to 13 are numbered last but slot into the phases
they serve: plan 12 refines the chunking strategy that plan 08 builds on,
plan 13 supplies the `doctor` diagnostics that Phase 10 calls for, and plan 11
turns the manual `benchmark-diff` workflow into an automated gate. Plan 14
adds a reviewable Markdown extraction stage and a per-document chunk geometry
in Phase 3, extends the parent-child chunking of Phase 8, and supplies the
read-only audit view that Phase 10 shows. Plan 15 adds source eligibility
filtering and an upstream quality gate in Phase 5, and the optional contextual
summaries in Phase 8.

> **Ordering correction applied after the backend-separation work.** Plan 15
> contributes to Phase 5, which precedes Phase 6 (plan 06) and Phase 7 (plan
> 07), so plan 15 now sits *before* both in the pending list. The ordering is
> not cosmetic: plan 06's cache key must include the active filter, and the
> filter is plan 15's. Enabling the cache before the filter lands would serve
> a cached answer produced under a different filter.
>
> Plan 12 now precedes plan 08 and plan 14's chunker integration, because
> plan 14 §6.1 reuses plan 12's `StructuralBlock` parser and
> `split_markdown_table()` rather than adding a second Markdown parser.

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
