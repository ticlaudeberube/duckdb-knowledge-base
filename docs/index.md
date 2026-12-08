# Documentation

Start here for the DuckDB Knowledge Base documentation.

## Architecture and usage

- [System architecture](./architecture.md) — runtime components, storage,
  ingestion, and deployment.
- [Embedding strategy](./embedding-strategy.md) — chunking, Ollama task prefixes,
  vector dimensions, hybrid retrieval, and reindex requirements.
- [Extraction backends](./extraction-backends.md) — Docling versus PyMuPDF,
  per-backend Markdown buffers, profiling, and the quality gate.
- [Multi-hop retrieval usage](./multi-hop-usage.md) — chat query contextualization,
  second-hop enablement, runtime flow, stop rules, evaluation, and interpretation.
- [README](../README.md) — setup, configuration, and everyday CLI/web usage.

## Plans

Plans live in `docs/plans/` and are named `NN-<name>-plan.md`. The number is
the file's position in the documentation hierarchy, not the delivery order.

- [Roadmap](./roadmap.md) — ordered project work, dependencies, and completion
  gates.
- [Plan 01: Whole-project review](./plans/01-whole-project-review-plan.md) —
  review scope and review/reporting process.
- [Plan 02: Multi-turn chat and multi-hop RAG](./plans/02-multi-hop-chat-plan.md)
  — scoped design and staged implementation plan.
- [Plan 03: Profiling and A/B benchmarking](./plans/03-profiling-and-benchmarking-plan.md)
  — stage telemetry, footprint capture, and the `benchmark-diff` reporter.
- [Plan 04: Efficiency upgrades](./plans/04-efficiency-plan.md) — **partially
  delivered** (embedding adapter consolidated; incremental ingestion, RRF,
  streaming, and diagnostics pending).
- [Plan 05: Incremental SHA-256 ingestion](./plans/05-incremental-sha256-ingestion-plan.md)
  — **partially delivered** (`indexed_documents` foundation exists; true
  incremental behavior pending).
- [Plan 06: Semantic query cache](./plans/06-semantic-query-cache-plan.md) —
  **implemented, gated** DuckDB-native cache with corpus-version invalidation.
- [Plan 07: Local ONNX cross-encoder reranking](./plans/07-onnx-cross-encoder-reranking-plan.md)
  — **implemented, gated** CPU-friendly rerank stage after hybrid retrieval.
- [Plan 08: Parent-child contextual chunking](./plans/08-parent-child-contextual-chunking-plan.md)
  — **planned** small search children mapped to bounded parent context.
- [Plan 09: MCP server and Streamlit citation UX](./plans/09-mcp-server-and-streamlit-ux-plan.md)
  — **planned** MCP tools and interactive source inspection.
- [Plan 10: GraphRAG implementation](./plans/10-graphrag-implementation-plan.md)
  — **planned** gated property-graph indexing and retrieval.
- [Plan 11: Golden corpus and CI regression gate](./plans/11-golden-corpus-and-ci-regression-plan.md)
  — **partially delivered** local real-corpus benchmark uses the current
  `data/ingestion` PDFs and 25 grounded questions; portable retrieval-only CI
  and baseline gate remain pending.
- [Plan 12: Structure-aware chunker](./plans/12-structure-aware-chunker-plan.md)
  — **partially delivered** (`StructuralBlock` and table-splitting primitives;
  ingestion integration pending).
- [Plan 13: Backup, doctor, and compaction CLI](./plans/13-backup-doctor-compaction-plan.md)
  — **planned** safe snapshots, read-only diagnostics, and index compaction.
- [Plan 14: Markdown buffer, profiling agent, and audit](./plans/14-markdown-buffer-profiler-audit-plan.md)
  — **partially delivered** (buffers, profiling metadata, and telemetry exist;
  chunker integration and audit remain pending).
- [Plan 15: Metadata filtering, contextual summaries, and quality gate](./plans/15-metadata-contextual-quality-gate-plan.md)
  — **partially delivered** (deterministic scoring/quarantine and gated metadata
  filtering exist; contextual summaries remain pending).
