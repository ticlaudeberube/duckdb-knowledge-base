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
  or ranking changes in normal use.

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

**Exit:** retrieval changes improve or preserve answer grounding and source
relevance; added complexity has measured value.

## Phase 5: expand text ingestion

- Plain text `.txt` and Markdown `.md` ingestion are implemented with UTF-8
  reading.
- DOCX `.docx` ingestion is implemented for paragraphs and tables.
- Encoding detection remains deferred; sources are explicitly read as UTF-8
  unless DOCX provides its own text representation.
- Add malformed-file handling, encoding fixtures, embedded DOCX content handling,
  and richer Markdown/section metadata as separate work.
- Preserve source paths and heading or section metadata only when extraction
  provides reliable values.

## Phase 6: deliver conversation-aware single-hop chat

- Add minimal DuckDB conversation persistence through a dedicated store.
- Add bounded recent history and shared `ChatService` behavior for CLI and
  Streamlit.
- Keep `ask()` stateless and backward compatible.
- Enforce prompt context limits and preserve source snapshots with answers.

**Exit:** sessions persist across reruns/restarts, tests pass, and the
single-hop conversation flow does not regress groundedness or overflow context.

## Phase 7: stream answers and add diagnostics

- Add narrow Ollama answer-streaming protocols and fake-provider tests.
- Stream complete answers through Streamlit only after retrieval finishes.
- Persist the answer and sources only after a successful stream completes.
- Add `stats` for database size and chunk/document/index status.
- Add `doctor` for Ollama reachability and configured model availability.
- Keep read-only diagnostics from initializing or rebuilding database indexes.
- Document direct-host and Docker-host resolution consistently.

**Exit:** streaming is observable and testable, and operators can diagnose index
and Ollama state without modifying the database.

## Phase 8: evaluate rewriting and a second retrieval hop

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

## Phase 9: polish and maintain

- Add session selection or lifecycle controls only when usage requires them.
- Optimize measured bottlenecks rather than speculative ones.
- Keep README, architecture, configuration examples, and CLI help consistent.
- Repeat the evaluation suite after changes to models, embeddings, chunking, or
  ranking.

**Exit:** user-facing behavior and operational expectations are documented and
remain verifiable.
