# Project Roadmap

This roadmap orders the project review and planned multi-turn chat work. It
prioritizes correctness and evidence quality before adding model calls or
interface features. There are no calendar dates; each phase starts when its
prerequisites and exit criteria are met.

## Implementation status

The following review and MVP work is implemented:

- stale-source reconciliation;
- transactional source replacement;
- chunk-level provenance;
- fixed retrieval and Ollama-failure tests;
- narrow SOLID protocols for retrieval, embedding, extraction, and answer
  generation;
- persisted single-hop chat sessions through `ConversationStore`;
- CLI and Streamlit chat session entry points;
- environment-driven chunking, retrieval, prompt, history, and web settings.
- UTF-8 plain-text and Markdown ingestion;
- DOCX paragraph and table ingestion.
- feature-gated evidence-gap second-hop retrieval.

The following items remain planned:

- opt-in query rewriting;
- multi-hop quality and go/no-go evaluation;
- enabling the feature-gated second-hop foundation in normal use only after
  it demonstrates an answer-quality benefit.

For detailed review scope, see the [whole-project review plan](./plans/whole-project-review-plan.md).
For multi-turn chat implementation details, see the
[multi-hop chat plan](./plans/multi-hop-chat-plan.md).

## Phase 0: establish the baseline

- Run tests, lint, formatting, and the documented local/Docker workflows.
- Confirm supported operating systems and dependency installation paths.
- Create a small retrieval evaluation set using the current single-turn flow.
- Record baseline answer quality, source relevance, ingestion time, and errors.

**Exit:** current behavior and supported runtime matrix are documented, and
baseline checks are repeatable.

## Phase 1: fix correctness and operational risks

- Define and test ingestion failure semantics; avoid silently presenting a
  partially refreshed corpus as a complete reindex.
- Ensure dependency declarations and user-facing setup instructions agree for
  supported platforms.
- Add clear limits and validation for uploaded files and report indexing
  failures by source.
- Clarify and enforce the documented sequential-use policy for DuckDB writers.

**Exit:** failure cases are explicit, recoverable, and covered by tests.

## Phase 2: improve test seams without over-abstracting

- Add focused tests for `ask()`, full ingestion orchestration, CLI behavior,
  and settings validation.
- Inject Ollama operations at the application boundary so unit tests can use
  deterministic fakes.
- Keep protocols narrow and introduce them only where they simplify testing
  or separate a real responsibility.

**Exit:** core domain behavior can be tested without running Ollama, and
integration paths have explicit coverage.

## Phase 3: improve retrieval evidence

- Return named search results with chunk IDs and ranking details.
- Evaluate chunk boundaries, hybrid ranking, and source attribution using the
  baseline set.
- Preserve page/section metadata when available; do not claim metadata that
  extraction does not provide.
- Profile full-folder reindexing before considering incremental indexing.

**Exit:** retrieval changes improve or preserve answer grounding and source
relevance; added complexity has measured value.

## Phase 3.1: expand text ingestion

- Plain text `.txt` and Markdown `.md` ingestion are implemented with UTF-8
  reading.
- DOCX `.docx` ingestion is implemented for paragraphs and tables.
- Encoding detection remains deferred; sources are explicitly read as UTF-8
  unless DOCX provides its own text representation.
- Add malformed-file handling, encoding fixtures, embedded DOCX content handling,
  and richer Markdown/section metadata as separate work.
- Preserve source paths and heading or section metadata only when extraction
  provides reliable values.

## Phase 4: deliver conversation-aware single-hop chat

- Add minimal DuckDB conversation persistence through a dedicated store.
- Add bounded recent history and shared `ChatService` behavior for CLI and
  Streamlit.
- Keep `ask()` stateless and backward compatible.
- Enforce prompt context limits and preserve source snapshots with answers.

**Exit:** sessions persist across reruns/restarts, tests pass, and the
single-hop conversation flow does not regress groundedness or overflow context.

## Phase 5: evaluate rewriting and a second retrieval hop

- Keep standalone-query rewriting deferred until it is needed for measured
  follow-up failures.
- Evaluate the feature-gated evidence-gap detector and one additional retrieval
  pass against the baseline single-hop and conversation-aware flows.
- Keep `RAG_MULTI_HOP_ENABLED=false` and `RAG_MAX_HOPS=1` until evaluation
  demonstrates a benefit.
- Track latency, unsupported claims, duplicate queries, and context usage.

**Exit:** each enabled capability meets quality and stopping-rule gates; remove
or keep disabled any capability that fails them.

## Phase 6: polish and maintain

- Add session selection or lifecycle controls only when usage requires them.
- Optimize measured bottlenecks rather than speculative ones.
- Keep README, architecture, configuration examples, and CLI help consistent.
- Repeat the evaluation suite after changes to models, embeddings, chunking, or
  ranking.

**Exit:** user-facing behavior and operational expectations are documented and
remain verifiable.
