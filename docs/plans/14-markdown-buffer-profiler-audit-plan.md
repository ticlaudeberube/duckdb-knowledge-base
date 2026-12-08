# Implementation Plan: Markdown Extraction Buffer, Profiling Agent & Retrieval Audit

> **Roadmap:** This plan contributes to
> [Roadmap Phase 3 (incrementally ingest unchanged files)](../roadmap.md),
> [Phase 8 (parent-child contextual chunking)](../roadmap.md), and
> [Phase 10 (stream answers and add diagnostics)](../roadmap.md).
>
> **Related:** [Plan 03](./03-profiling-and-benchmarking-plan.md) (telemetry and
> `benchmark-diff`), [Plan 04](./04-efficiency-plan.md) (incremental ingestion,
> RRF), [Plan 05](./05-incremental-sha256-ingestion-plan.md) (`indexed_documents`
> and the NEW/MODIFIED/DELETED classification),
> [Plan 08](./08-parent-child-contextual-chunking-plan.md) (parent/child units),
> [Plan 09](./09-mcp-server-and-streamlit-ux-plan.md) (MCP tools and citations),
> [Plan 11](./11-golden-corpus-and-ci-regression-plan.md) (CI determinism),
> [Plan 12](./12-structure-aware-chunker-plan.md) (structure-aware splitting), and
> [Plan 13](./13-backup-doctor-compaction-plan.md) (`doctor` and `compact`).
>
> **Supersedes:** the earlier unnumbered draft `plan_adaptation_rag_duckdb.md`,
> which proposed the same three-stage design but conflicted with the plans above
> and with the current module layout.

**Target Repository:** `duckdb-knowledge-base`
**Goal:** Insert a reviewable Markdown extraction buffer between file ingestion
and indexing, adapt chunk geometry to each document's structure, and expose a
read-only audit of the resulting index — without breaking the measured baseline
or the dual-backend extraction parity the repository depends on.

## Current Status Snapshot

Partially delivered: `extraction.py`, per-backend buffer directories,
mtime-based extraction skipping, `extracted_documents`, deterministic Markdown
cleanup, `extract`, `ingest --full`, profiling metadata, and
`extract_ms`/`profile_ms` telemetry exist.

Still pending: persisted `ingestion_ms`, strategy metadata, active profile
geometry, chunker integration, and benchmark results. `RAG_OCR_LANGUAGES`,
`RAG_TABLE_MODE`, Ollama vision fallback, extraction routing, telemetry snapshot
fields, and the read-only Audit & Quality tab are implemented. Buffer indexing
requires `RAG_MARKDOWN_BUFFER_ENABLED=true`; `ingest --full` alone does not imply
it.

---

## 1. Objective & Architecture

Today a PDF is parsed and chunked in one pass, so the extracted text is never
persisted, never reviewable, and never re-usable. This plan splits ingestion
into three explicit stages:

```text
[data/ingestion/*.pdf]
       |
       v  1. CLI `extract`  — Docling (Docker/Linux) or PyMuPDF + Vision OCR (macOS)
[data/markdown/*.md]  -->  DuckDB `extracted_documents` (source SHA-256, mtime, md SHA-256)
       |
       v  2. CLI `ingest`   — profiling agent + HierarchicalChunker + batched Nomic
[DuckDB `rag.duckdb`] -->  `indexed_documents`, `parent_chunks`, `child_chunks` (HNSW + FTS)
       |
       v  3. Streamlit      — "Audit & Quality" tab (read-only)
```

### Design principles

* **Reviewable intermediate artifact.** The Markdown buffer is the unit a human
  can open in an editor, correct, and re-index. Its content hash is tracked
  separately from the PDF's, so a manual edit is a first-class change signal.
* **One extractor contract.** Stage 1 reuses the existing routing in
  `ingestion.py` (`RoutedDocumentExtractor`) so both backends still produce the
  same normalized output. The plan adds *options* to the Docling path, never a
  second extraction pipeline.
* **Additive storage.** Every table and column this plan introduces is
  `CREATE TABLE IF NOT EXISTS` or `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`, so
  existing `rag.duckdb` files keep opening.
* **Measured, not assumed.** The buffer, the agent, and the parent/child
  topology all stay behind the roadmap's evaluation gates. Nothing becomes the
  default until `benchmark-diff` shows a positive delta against the Phase 1
  baseline.

### What this plan explicitly does *not* change

* It does not add a document table or a `doc_id` column. Provenance stays on the
  existing absolute `source` path (plan 05, plan 12, plan 13 all rely on this).
* It does not replace `chunk_text()`. The flat splitter stays the default
  strategy until plan 08 and plan 12 are measured (see §6.4).
* It does not add a second embedding path. All document embeddings continue to
  flow through `DocumentEmbedder.embed_documents()` (plan 04, Phase 2.3).
* It does not change retrieval scoring. The audit tab reports whatever fusion
  is active (see §7.2).

---

## 2. Configuration

### New settings

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `RAG_MARKDOWN_DIR` | `data/markdown` | Where `extract` writes the Markdown buffer |
| `RAG_AGENT_MODE` | `heuristic` | Profiling backend: `heuristic` or `llm` |
| `RAG_OCR_LANGUAGES` | `fr-FR,en-US` | OCR language list for the extraction stage |
| `RAG_TABLE_MODE` | `accurate` | Docling table structure mode: `fast` or `accurate` |

Add them to `Settings` in `src/duckdb_knowledge_base/config.py` using the
existing helpers: `_bool_from_env` for booleans, `_positive_int_from_env` for
integers, and a new small parser for the comma-separated language list and the
two enumerated modes. Reject unknown mode values at startup, in line with the
"Fail Fast & Explicitly" rule in `.agents/architecture-standards/SKILL.md`.

### Ownership of the chunking variables

The chunk-geometry variables belong to the plans that introduced them and are
**not** redefined here:

| Variable | Introduced by | Note |
| :--- | :--- | :--- |
| `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP` | current baseline | Flat chunking |
| `RAG_CHUNK_STRATEGY`, `RAG_CHUNK_MAX_HARD_SIZE` | plan 12 | `structural` vs `fixed` |
| `RAG_CHUNKING_STRATEGY` | plan 08 | `flat` vs `parent_child` |
| `RAG_PARENT_CHUNK_SIZE`, `RAG_PARENT_CHUNK_OVERLAP`, `RAG_CHILD_CHUNK_SIZE`, `RAG_CHILD_CHUNK_OVERLAP` | plan 08 | Parent/child geometry |

> The three similarly named strategy variables are distinct settings and must
> not be conflated: `RAG_CHUNK_STRATEGY` (plan 12) selects the *splitter*,
> `RAG_CHUNKING_STRATEGY` (plan 08) selects the *index topology*, and the
> agent's profile sizes are a per-document override of the plan 08 geometry
> (see §6). The README configuration table must document all three once the
> corresponding plans land.

### `.env.example` and `compose.yaml`

Add the four new variables to `.env.example` with the comments already used
there, and pass them through **both** services in `compose.yaml` (`rag` and
`web`), following the `${VAR:-default}` pattern.

> **No volume changes are needed.** `compose.yaml` already mounts the host
> `./data` directory at `/data`, so `data/markdown` is inside the mounted tree
> and is visible to the container *and* to the host editor. The compose file is
> `compose.yaml`; there is no `docker-compose.yml` in this repository.

### Operational notes

* `RAG_OCR_LANGUAGES` reaches Docling's EasyOCR engine as a list of codes. A
  bare code (`fr`, `en`) is passed to the engine untouched; a BCP-47 tag must
  carry Docling's `iso:` prefix. On the macOS path the same list is handed to
  Apple Vision as `language_preference`, which accepts Vision's own language
  identifiers.
* Adding a language to EasyOCR pulls a recognition model at first use. The
  Docker image caches models in the `docling_cache` volume, so pin the language
  list in `.env` before the first container run.
* `RAG_TABLE_MODE=accurate` is materially slower than `fast` on CPU. It is the
  default because the point of the buffer is a faithful Markdown rendering,
  but it is the first knob to relax if extraction time is too slow.

---

## 3. DuckDB Schema

All DDL is created in `ChunkStore.__init__` in
`src/duckdb_knowledge_base/store.py` (there is no `db.py` module;
`database.py` only owns the connection lifecycle).

### 3.1 Extraction bookkeeping — new table

```sql
CREATE TABLE IF NOT EXISTS extracted_documents (
    source VARCHAR NOT NULL,
    backend VARCHAR NOT NULL,   -- 'docling' or 'pymupdf'
    md_path VARCHAR NOT NULL,   -- absolute path of the Markdown buffer file
    source_sha256 VARCHAR NOT NULL,  -- SHA-256 of the source file
    source_mtime_ns BIGINT NOT NULL,
    md_sha256 VARCHAR NOT NULL,      -- SHA-256 of the Markdown (detects manual edits)
    table_count INTEGER NOT NULL,    -- tables detected during extraction
    extraction_ms INTEGER NOT NULL,
    extracted_at TIMESTAMP NOT NULL,
    PRIMARY KEY (source, backend)
);
```

The primary key is `(source, backend)` rather than `source` alone. The two
extraction backends produce different text for the same source file, so a
single-column key would let one backend's buffer silently overwrite the
other's. The buffer root holds one subdirectory per backend, and the `backend`
column records which one a row belongs to.

`source` uses the same absolute-path convention as `chunks.source` and
`indexed_documents.source`.

### 3.2 Indexed documents — plan 05's table, extended additively

Plan 05 defines `indexed_documents` with exactly five columns. This plan does
**not** redefine that table; it adds nullable columns so plan 05's DDL stays
valid on its own:

```sql
ALTER TABLE indexed_documents ADD COLUMN IF NOT EXISTS agent_profile VARCHAR;
ALTER TABLE indexed_documents ADD COLUMN IF NOT EXISTS agent_rationale VARCHAR;
ALTER TABLE indexed_documents ADD COLUMN IF NOT EXISTS ingestion_ms INTEGER;
```

`agent_profile` holds the profile name (for example `TABLE_CENTRIC`),
`agent_rationale` holds a short human-readable justification, and
`ingestion_ms` records the stage-2 wall time. All three are nullable so
documents indexed before this plan keeps working.

### 3.3 Parent and child chunks — plan 08's tables

The parent/child tables are defined by plan 08. This plan adds **no** columns
and no second copy of `source` on the child table; provenance is inherited
through `parent_id`. See §12 for the note this plan adds to plan 08.

### 3.4 Index metadata

Record the active strategies in `rag_metadata`, next to the existing
`embedding_dimensions` and `embedding_model` keys, so a mismatch is detected the
same way an embedding-model change is:

| Key | Value | Introduced by |
| :--- | :--- | :--- |
| `chunking_strategy` | `flat` or `parent_child` | plan 08 |
| `chunk_strategy` | `fixed` or `structural` | plan 12 |
| `agent_mode` | `heuristic` or `llm` | this plan |

A recorded value that disagrees with the current run requires an offline
rebuild, exactly as plan 08 and plan 12 require for their own storage changes.

---

## 4. Stage 1 — `extract` (Markdown buffer)

### 4.1 Module boundary

There is no `extractor.py` module today: extraction lives in
`src/duckdb_knowledge_base/ingestion.py` as `NativeDocumentExtractor`,
`DoclingDocumentExtractor`, and `RoutedDocumentExtractor`. This plan adds
`src/duckdb_knowledge_base/extraction.py` for the *buffer* concern only —
running the extractor, writing the Markdown file, and tracking the hashes.
The extractor classes themselves stay in `ingestion.py` so the existing
`document_extractor` injection point used by `ingest_folder()` keeps working.

This follows the Single Responsibility rule in
`.agents/architecture-standards/SKILL.md`: `app.py` stays UI-only, and
`ingestion.py` stays the orchestrator.

### 4.2 Backend parity is mandatory

`.agents/document-ingestion/SKILL.md` requires that Docker/Linux and direct
macOS runs produce the same normalized output. The extraction stage therefore
gates the new options by backend:

* **Docling path (Docker/Linux):** `do_ocr=True`, `do_table_structure=True`,
  and a table-structure mode selected by `RAG_TABLE_MODE`
  (`TableStructureOptions(mode=TableFormerMode.ACCURATE)` for `accurate`,
  `TableFormerMode.FAST` for `fast`), with cell matching enabled
  (`do_cell_matching=True`). OCR languages are passed to the EasyOCR engine
  through `EasyOcrOptions`.
* **macOS path (direct `uv` run):** PyMuPDF extracts native PDF text and Apple
  Vision OCR reads scanned pages and images. Vision does the OCR, so
  `RAG_OCR_LANGUAGES` is passed as its `language_preference` and
  `RAG_TABLE_MODE` has no equivalent and is recorded as not applied.

The Docling option classes live in `docling.datamodel.pipeline_options`
(`EasyOcrOptions`, `TableStructureOptions`, `TableFormerMode`) and are imported
lazily inside the Docling branch, because `docling` is an optional,
Linux-only dependency (`pyproject.toml` extra `docling`). Never import them at
module scope, or macOS startup and `pytest` would fail.

The converter is configured through `DocumentConverter(format_options=...)`
keyed by `InputFormat.PDF` with a `PdfFormatOption`; a converter built with
default options cannot have its OCR and table behaviour changed afterwards.

### 4.3 Markdown cleanup

`clean_and_merge_markdown(text)` in `extraction.py`:

1. Replace non-breaking spaces (`\xa0`) with ordinary spaces.
2. Detect a table split across a page boundary — a repeated header row and
   separator immediately after a page break — and merge the fragments into one
   continuous table.
3. Normalize line endings and write the file as UTF-8.

### 4.4 Incremental behaviour

Reuse plan 05's fast-path/deep-path rule: compare `mtime_ns` first, compute
SHA-256 only when the metadata differs or `--verify-hashes` is passed. An
unchanged source is skipped entirely and reported as `Skipped`.

Each extraction is recorded in `extracted_documents` in the same transaction
that writes the Markdown file, so the buffer and its bookkeeping cannot
disagree.

### 4.5 Deletion sync

If a source PDF disappears, its Markdown buffer file and its
`extracted_documents` row must go too. Plan 05 purges stale rows for missing
files; this plan extends that rule to the buffer directory so an orphaned
`.md` file can never be indexed as if it were a current document.

---

## 5. Stage 2 — the profiling agent

### 5.1 Module and contract

New module `src/duckdb_knowledge_base/agent_profiler.py` exposing a small
`DocumentProfiler` Protocol with a single `profile(text) -> DocumentProfile`
method, implemented by two backends:

* `HeuristicProfiler` — deterministic, no model call. The default.
* `LlmProfiler` — asks `OLLAMA_CHAT_MODEL` for a classification, enabled with
  `RAG_AGENT_MODE=llm`.

`DocumentProfile` is a frozen dataclass carrying the profile name, the parent
size, the child size, the child overlap, and a short rationale string.

### 5.2 Profiles

| Profile | Detection rule | `parent_size` | `child_size` | `child_overlap` | Purpose |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `TABLE_CENTRIC` | ≥ 8 real tables and table lines > 15 % of non-empty lines | `2500` | `500` | `50` | Avoid cutting large financial or technical tables |
| `HIERARCHICAL` | ≥ 5 structural headings | `1500` | `300` | `50` | The plan 08 default for structured sections |
| `DENSE_NARRATIVE` | fewer than 5 headings (scans, unstructured prose) | `1200` | `300` | `75` | Larger overlap preserves narrative continuity |

The `HIERARCHICAL` row matches plan 08's defaults exactly, so an unprofiled
document and a `HIERARCHICAL` document chunk identically.

> **Correction applied after implementation.** The original rules were "lines
> containing `|` > 25 %" and "5 or more `#` headings". Neither held against the
> real corpus:
>
> * The PDF backends emit a synthetic `## Page N` marker per page, so a
>   315-page book appeared to have 315 headings and *every* document classified
>   as `HIERARCHICAL`. The agent was a no-op on the whole corpus. Headings are
>   now counted with `count_content_headings()`, which excludes page markers.
> * The pipe threshold fired on no document at all, because the PyMuPDF
>   backend splits a rendered table row into one column per line, leaving runs
>   of pipe lines with no separator row. Table content is now counted with
>   `count_table_lines()`, which requires a valid separator row.
>
> The thresholds are also now relative to the document's own size, so they
> hold for a four-page memo and a three-hundred-page book alike. Measured
> against the real corpus, the rules now produce a spread of profiles rather
> than one profile for every document.

### 5.3 LLM mode

In `llm` mode the agent sends the first 1,500 characters of the document to
`OLLAMA_CHAT_MODEL` and asks it to name one of the three profiles. The
response is parsed defensively: an unparsable or unknown answer falls back to
the heuristic result rather than failing the document, mirroring the
per-chunk error isolation plan 10 requires for graph extraction.

`llm` mode costs an extra model call per document, so it is opt-in and must
never be the default.

### 5.4 Determinism in CI

Plan 11's regression gate runs in CI without a model server. The CI workflow
must pin `RAG_AGENT_MODE=heuristic` so the golden baseline stays reproducible,
and the agent mode must appear in the evaluation report's configuration
snapshot (see §8.5).

---

## 6. Stage 2 — chunking and embedding

### 6.1 Reuse plan 08 and plan 12; do not duplicate them

`HierarchicalChunker` belongs to plan 08 and lives in
`src/duckdb_knowledge_base/chunking.py` next to the existing `chunk_text()`.
This plan does not reimplement it; it supplies the geometry.

The chunker must reuse plan 12's `StructuralBlock` parser and
`split_markdown_table()` rather than adding a second Markdown parser. Plan 12
already owns heading tracking, atomic code blocks, header-preserving table
splitting, and semantic paragraph boundaries.

> **Ceiling interaction.** Plan 12's `RAG_CHUNK_MAX_HARD_SIZE` (default `2000`)
> is the hard limit for an atomic table or code block that cannot be split.
> The `TABLE_CENTRIC` profile's `parent_size` of `2500` exceeds that ceiling.
> When a table block exceeds the ceiling it stays atomic and the parent that
> holds it is allowed to exceed `parent_size` up to the ceiling, rather than
> being split mid-table. This is the documented reconciliation of the two
> plans.

### 6.2 Contextual header

Use plan 08's contextual prefix unchanged:

```python
def format_contextual_child(filename: str, section: str | None, child_text: str) -> str:
    header = f"Document: {filename}"
    if section:
        header += f" | Section: {section}"
    return f"{header}\n{child_text}"
```

Embed with `format_embedding_input(text, model, "document")` from
`src/duckdb_knowledge_base/embeddings.py` so the Nomic `search_document: `
prefix stays in one place. Do not hand-build the prefix.

### 6.3 Embedding path

All document embeddings go through `DocumentEmbedder.embed_documents()`, the
single Ollama adapter, batched by `RAG_EMBEDDING_BATCH_SIZE` (default `64`).
This plan adds no second embedding path, per plan 04 Phase 2.3.

### 6.4 Strategy gating

The agent only affects the parent/child topology. While
`RAG_CHUNKING_STRATEGY=flat` (the default until plan 08 is measured), the
profile is still recorded in `indexed_documents.agent_profile` and
`agent_rationale`, so the audit tab can show what the agent *would* have
chosen, but the flat splitter is used unchanged.

---

## 7. Stage 3 — the audit module and Streamlit tab

### 7.1 Module boundary

New module `src/duckdb_knowledge_base/audit.py` holds the read-only analytics
queries. `app.py` only renders them; it must not contain SQL. Keeping the
queries in a separate module lets plan 09's MCP server expose the same
information later without duplicating logic.

> **The quality gate does not live here.** The gate in
> [plan 15](./15-metadata-contextual-quality-gate-plan.md) *writes* status and
> runs during ingestion, so it belongs in its own module
> (`src/duckdb_knowledge_base/quality.py`). This module stays read-only; it may
> read the gate's results, but it does not own them.

### 7.2 Queries

**Pipeline status and agent decisions.** Joins the extraction stage to the
indexing stage. Because the current implementation records the original source
path (not the buffer path) on `indexed_documents.source`, the join key is the
original source:

```sql
SELECT e.source, e.table_count, e.extraction_ms,
       i.agent_profile, i.agent_rationale, i.chunk_count, i.indexed_at
FROM extracted_documents e
LEFT JOIN indexed_documents i ON e.source = i.source
ORDER BY e.extracted_at DESC;
```

A row whose `agent_profile` is `NULL` was indexed without the agent. A row
whose `i.source` is `NULL` was extracted but never indexed.

**Manual-edit drift.** Compares the buffer's extracted hash with the hash that
was indexed. The current implementation hashes the original source when writing
`indexed_documents`; buffer-mode indexing must first record the buffer's hash
instead, or drift detection cannot distinguish a manual buffer edit from a PDF
edit. Once that behavior is atomic with indexing, the query is:

```sql
SELECT e.source, e.md_path, e.md_sha256 AS extracted_sha256,
       i.sha256_hash AS indexed_sha256
FROM extracted_documents e
JOIN indexed_documents i ON e.source = i.source
WHERE e.md_sha256 <> i.sha256_hash;
```

Any row here is a buffer file that was edited by hand after extraction and has
not been re-indexed.

**Possible truncated tables.** A heuristic that flags parent content containing
pipe characters but no table separator. This is a *candidate* list for a human
to inspect, not proof of a defect: plan 12's `split_markdown_table()` is the
mechanism that actually prevents truncated tables.

**Child size distribution.** Shows how the agent's sizes actually landed,
which is the quickest way to spot a profile that did not fit the document.
Join through the parent so the count is attributed to the source:

```sql
SELECT p.source,
       COUNT(*) AS total_children,
       MIN(LENGTH(c.contextual_text)) AS min_chars,
       ROUND(AVG(LENGTH(c.contextual_text))) AS avg_chars,
       MAX(LENGTH(c.contextual_text)) AS max_chars
FROM child_chunks c
JOIN parent_chunks p ON p.parent_id = c.parent_id
GROUP BY p.source;
```

**Live retrieval probe.** Runs `ChunkStore.search_with_ids()` for a typed
query and shows the matched children and the parent that would be handed to the
model.

> **Scoring.** The probe displays the score produced by the *active* fusion.
> Today that is the weighted normalized score in `ChunkStore.search_with_ids()`;
> after plan 04 Phase 3 it becomes RRF. The audit tab must read the score from
> the result objects rather than recomputing or naming a specific formula, so
> it stays correct across that change.

### 7.3 Streamlit tab

Add an `Audit & Quality` tab to `app.py` that renders the queries above. The
tab is read-only: it must not create, rebuild, or modify any index, which
matches the rule plan 13 sets for `doctor` and plan 04 sets for `stats`.

Because `ChunkStore.__init__` runs `CREATE TABLE IF NOT EXISTS`,
`CREATE INDEX IF NOT EXISTS`, and `CREATE SEQUENCE IF NOT EXISTS`, a truly
read-only path needs an entry point that skips the constructor. Plan 13
requires the same treatment for `doctor`; the two must share that entry point
rather than each inventing one.

---

## 8. CLI

### 8.1 New `extract` subcommand

Register in `build_parser()` in `src/duckdb_knowledge_base/cli.py`:

```bash
uv run duckdb-knowledge-base extract
```

Processes the supported files in `RAG_INGEST_DIR` and writes Markdown into
`RAG_MARKDOWN_DIR`. Prints a plan 05 style summary:
`Extracted: 2 | Skipped: 14 | Failed: 0`.

### 8.2 `ingest` changes

`ingest` now walks the Markdown buffer. Files that were already extracted are
not re-parsed: the buffer's Markdown is the input, and the PDF is only
consulted for its recorded hash.

Sources that were never extracted (plain `.md`, `.txt`, `.docx` in the
ingestion folder) keep today's direct path, so the buffer is an opt-in stage
for PDFs and images rather than a new requirement for every document.

### 8.3 `ingest --full`

```bash
uv run duckdb-knowledge-base ingest --full
```

Runs `extract` and then `ingest`.

> **Disambiguation from plan 05.** Plan 05 introduces `--force` (re-extract
> despite an unchanged source mtime) and `--keep-missing` (do not purge rows for
> missing files). `--full` is a *different* flag with a different meaning: it
> chains the two stages. Buffer indexing still requires
> `RAG_MARKDOWN_BUFFER_ENABLED=true`; do not make `--full` silently imply a
> different indexing input.

### 8.4 Telemetry

The stage names already implemented in `src/duckdb_knowledge_base/telemetry.py`
are `parse_ms`, `chunk_ms`, `embed_ms`, and `duckdb_write_ms` for ingestion,
and `cache_lookup_ms`, `query_embed_ms`, `vector_fts_ms`, `rerank_ms`,
`graph_traverse_ms`, `rewrite_ms`, `evidence_gap_ms`, and `llm_generate_ms` for
retrieval. This plan adds:

* `extract_ms` — the wall time of the extraction stage.
* `profile_ms` — the wall time of the profiling agent.

Both are new ingestion-side stage names and must be added to
`INGESTION_STAGES` in `telemetry.py` so the collector's vocabulary stays
consistent.

The persisted `extraction_ms` and `ingestion_ms` columns are *aggregations*
recorded in DuckDB, not telemetry stage names. Do not conflate the two.

### 8.5 Configuration snapshot

`config_snapshot()` in `telemetry.py` must include the new flags and settings —
`RAG_MARKDOWN_DIR`, `RAG_AGENT_MODE`, `RAG_OCR_LANGUAGES`, `RAG_TABLE_MODE` —
so every evaluation report stays self-describing, as plan 03 requires.

---

## 9. Testing

Follow `.agents/pytest-testing-standards/SKILL.md`: offline, deterministic,
`tmp_path` databases, protocol-based fakes, and the pre-commit gate
`uv run pytest && uv run ruff check . && uv run ruff format --check .`.

### 9.1 Suites

| File | Covers |
| :--- | :--- |
| `tests/test_extraction.py` | Skip unchanged sources, record hashes, orphan-buffer purge, Markdown cleanup, cross-page table merge |
| `tests/test_agent_profiler.py` | Deterministic profile selection, rationale text, LLM-mode fallback on an unparsable reply |
| `tests/test_hierarchical_chunker.py` | Plan 08's chunker under agent-supplied geometry; plan 12's table splitting reused, not reimplemented |
| `tests/test_audit.py` | Each audit query returns the expected rows for a seeded `tmp_path` database |

### 9.2 Required cases

* A second extraction of an unchanged source performs **zero** extractor calls
  and **zero** Markdown writes.
* Deleting a source PDF removes its `extracted_documents` row and its buffer
  file.
* Editing a buffer `.md` by hand is detected as drift and triggers a
  re-index of that file only.
* A failed extraction leaves the previous buffer file and its row intact.
* The heuristic profiler maps a table-heavy document to `TABLE_CENTRIC` and a
  heading-heavy document to `HIERARCHICAL`, with no model call.
* The `llm` profiler falls back to the heuristic result when the model returns
  something unparsable.
* The audit queries never modify the database.
* HNSW and FTS indexes survive a close and reopen of a file-backed `tmp_path`
  database.

---

## 10. Measurement Gates

Every milestone is measured with `benchmark-diff` against the Phase 1 baseline
before the next one starts, using the roadmap's acceptance budget.

| Upgrade | Latency budget | Memory / disk budget | Quality gate |
| :--- | :--- | :--- | :--- |
| Markdown extraction buffer | Extraction stage under 3x the direct parse time for the same corpus | Buffer under 1.5x the size of the source corpus | Extracted text preserves the source tables and headings |
| Profiling agent (heuristic) | `profile_ms` under 5 ms per document | No additional resident memory | No regression in `recall_at_k` |
| Profiling agent (llm) | One extra model call per document, measured separately | No additional resident memory | Positive delta on `recall_at_k` before it is enabled |
| Parent-child chunking | `query_embed_ms` unchanged | Under 1.5x `db_file_mb` | Fewer truncated multi-sentence answers |

> The parent-child and agent rows restate the roadmap budgets so this plan can
> be read on its own. They are the same budgets, not new ones.

A change is kept only when it meets its latency, memory, and quality budget.
The buffer, the agent, and the parent/child topology each stay **disabled by
default** until their row passes.

---

## 11. Implementation Milestones

Each milestone names the skills it must follow, per the pattern in
[plan 04](./04-efficiency-plan.md).

- [ ] **11.1 Environment & configuration (partially delivered)** (`docker-and-ollama-ops`)
  - `RAG_MARKDOWN_DIR` and `RAG_AGENT_MODE` are implemented and passed through
    Compose.
  - `RAG_OCR_LANGUAGES`, `RAG_TABLE_MODE`, and `OLLAMA_VISION_MODEL` are
    implemented in `Settings`, `.env.example`, and both Compose services.
  - No volume changes: `./data` is already mounted at `/data`.
- [ ] **11.2 Schema (partially delivered)** (`duck-db-rag-storage`)
  - `extracted_documents` and the profile columns exist.
  - Add `ingestion_ms` and record `chunking_strategy`, `chunk_strategy`, and
    `agent_mode` in `rag_metadata`, with the same mismatch-means-rebuild rule.
- [ ] **11.3 Extraction stage (partially delivered)** (`document-ingestion`, `architecture-standards`)
  - `extraction.py`, cleanup, per-backend buffers, `extract`, mtime skipping,
    hash bookkeeping, and orphan-buffer purging exist.
  - Docling OCR/table option wiring and Ollama vision fallback are
    implemented; close remaining benchmark coverage and scanned-page edge cases.
- [ ] **11.4 Profiling agent (partially delivered)** (`architecture-standards`, `pytest-testing-standards`)
  - The `DocumentProfiler` protocol, deterministic heuristic backend, optional
    LLM backend, profile metadata, and `profile_ms` telemetry exist.
  - Add persisted `ingestion_ms` and complete the configuration snapshot fields.
- [ ] **11.5 Chunker integration** (`duck-db-rag-storage`)
  - Feed the profile geometry into plan 08's `HierarchicalChunker`, reusing
    plan 12's `StructuralBlock` parser and `split_markdown_table()`.
  - Keep the flat strategy as the default until the gate in §10 passes.
- [x] **11.6 Audit & dashboard** (`architecture-standards`, `duck-db-rag-storage`)
  - `src/duckdb_knowledge_base/audit.py` provides read-only document, quarantine,
    extraction, chunk, and database metrics.
  - `app.py` exposes the `Audit & Quality` tab with quarantine reasons,
    extraction buffers, passage length/distribution, and re-ingest controls.
- [ ] **11.7 Measurement & documentation (partially delivered)** (`docker-and-ollama-ops`)
  - User and architecture documentation now describes the implemented buffer,
    profiler, quality, and flag boundaries.
  - Record `benchmark-diff` results against the Phase 1 baseline for each
    remaining stage, and finish the missing settings and telemetry snapshot
    fields.

**Dependency order:** 11.1 → 11.2 → 11.3 → 11.4 → 11.5 → 11.6 → 11.7. The
chunker work (11.5) depends on plan 08's `HierarchicalChunker` and plan 12's
structural splitter; the dashboard (11.6) is independent of the chunker and can
land earlier.

---

## 12. Plan Compatibility Matrix

This table records how plan 14 interacts with the other plans. Keep it current
whenever any of these plans changes.

| Plan | Interaction | Rule |
| :--- | :--- | :--- |
| [03](./03-profiling-and-benchmarking-plan.md) | Compatible | Adds `extract_ms` and `profile_ms` to the ingestion stage vocabulary; the new settings join `config_snapshot()` |
| [04](./04-efficiency-plan.md) | Compatible | Reuses `DocumentEmbedder.embed_documents()` and the RRF path; no second embedding path is added |
| [05](./05-incremental-sha256-ingestion-plan.md) | Extends | `indexed_documents` keeps plan 05's five columns; the agent columns are additive `ALTER TABLE` statements. The NEW/MODIFIED/DELETED classification is reused, not replaced |
| [06](./06-semantic-query-cache-plan.md) | Compatible | The cache invalidates on `indexed_documents`, so a buffer edit that re-indexes a document invalidates the cache automatically |
| [07](./07-onnx-cross-encoder-reranking-plan.md) | Compatible | The rerank stage sits between fusion and prompt assembly and is unaffected by the buffer |
| [08](./08-parent-child-contextual-chunking-plan.md) | Extends | Supplies per-document geometry to plan 08's `HierarchicalChunker`; plan 08 owns the tables, the contextual prefix, and the migration rule |
| [09](./09-mcp-server-and-streamlit-ux-plan.md) | Extends | `audit.py` is written so plan 09's MCP tools can reuse its queries instead of duplicating them |
| [10](./10-graphrag-implementation-plan.md) | Compatible | Graph extraction runs on the same units; once plan 08 lands, `kg_relationships.chunk_id` must bind to the then-active index unit, not to the legacy `chunks.id` |
| [11](./11-golden-corpus-and-ci-regression-plan.md) | Compatible | CI pins `RAG_AGENT_MODE=heuristic` so the golden baseline stays reproducible |
| [12](./12-structure-aware-chunker-plan.md) | Extends | Reuses plan 12's `StructuralBlock` parser and `split_markdown_table()`; the `TABLE_CENTRIC` parent size is reconciled with plan 12's hard ceiling |
| [13](./13-backup-doctor-compaction-plan.md) | Compatible | `doctor`, `stats`, and `compact` operate on the *active* table set rather than a fixed schema; the audit tab and `doctor` share one read-only entry point |
| [15](./15-metadata-contextual-quality-gate-plan.md) | Extends | Plan 15's quality gate runs on the staged Markdown this plan produces, and its quarantined-files table lives in this plan's audit tab. The gate logic lives in its own module so this plan's `audit.py` stays read-only |
| [01](./01-whole-project-review-plan.md), [02](./02-multi-hop-chat-plan.md) | Unaffected | Historical records of completed work |

### Cross-plan corrections applied

This plan surfaced inconsistencies between existing plans. The following
corrections are applied to the other plans so the set stays consistent:

1. **Plan 08, schema block.** The SQL example used `doc_id` and `source_path`,
   which contradicts the schema note directly beneath it and the convention
   every other plan relies on. The SQL is corrected to the `source`
   convention.
2. **Plan 08, milestone 2.** The milestone named `retriever.py`, but plan 08's
   own section 4 states that no such module exists and that hybrid retrieval
   is `ChunkStore.search_with_ids()`. The milestone is corrected.
3. **Plan 10, `kg_relationships.chunk_id`.** The plan pins the column to
   `BIGINT` because it references the legacy `chunks.id`. That is correct
   today but breaks once plan 08 replaces the index units. The plan now states
   the binding must follow the active index unit.
4. **Plan 13, schema assumptions.** `doctor` is written against a fixed
   `chunks` table. It now states that it operates on the active table set.

### Corrections applied after implementation

The implementation of this plan measured the two extraction backends against
the real corpus and found that three of this plan's stated assumptions held
only for the Docling backend. The following corrections are now in the code.

5. **Backends keep separate buffer directories.** The two backends produce
   different text for the same source file, so one shared buffer directory
   would make the buffer ambiguous. The buffer root now holds one
   subdirectory per backend (`docling/` and `pymupdf/`), and
   `extracted_documents` is keyed by `(source, backend)` rather than `source`
   alone. See `src/duckdb_knowledge_base/extraction.py`.
6. **Page markers are not headings.** `extract_pdf_text` emits a synthetic
   `## Page N` marker per page. Counting those as headings made a 315-page
   book look like it had 315 headings, so every document classified as
   `HIERARCHICAL` and the profiler was a no-op. Headings are now counted with
   `count_content_headings()`, which excludes page markers.
7. **A pipe character is not a table.** The PyMuPDF backend frequently splits
   a rendered table row into one column per line, leaving runs of pipe lines
   with no separator row. The original 25 % pipe threshold therefore fired on
   no document at all while remaining far too low in principle. Table content
   is now counted with `count_table_lines()`, which requires a valid separator
   row, and the `TABLE_CENTRIC` rule additionally requires a minimum number of
   real tables.
8. **The quality gate counts corruption, not non-ASCII characters.** The
   planned rule penalized "the ratio of U+FFFD replacement characters and other
   non-standard symbols" above 2 %. The measured corpus is 4.2 % non-ASCII
   with **zero** replacement characters, so the rule would have quarantined a
   clean document. The gate now counts replacement characters, control
   characters, and recognised mojibake sequences; box-drawing characters are
   reported for the audit view but never penalized.
9. **The buffer root is configurable.** The planned `RAG_MARKDOWN_DIR` is the
   root of the per-backend directories, not a single buffer directory.

---

## 13. Open Questions

* Does the Markdown buffer become the canonical corpus, or stay a review aid
  with the source files remaining authoritative? The answer decides whether
  `ingest` may ever read a source document directly again.
* Should a manual buffer edit be promoted to a new extraction, or tracked as a
  local override that the next `extract` would overwrite? The current design
  treats it as drift to be re-indexed, so a conflicting manual edit is lost on
  the next extraction.
* Should the agent ever run in `llm` mode by default? The current answer is
  no, because it costs one model call per document.
