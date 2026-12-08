# Implementation Plan: Structure-Aware Markdown & Table Chunker

> **Roadmap:** This plan contributes to
> [Roadmap Phase 8 (parent-child contextual chunking)](../roadmap.md), where
> structural boundaries are preferred over flat character windows. It is a
> narrower, lower-risk slice of that work: it fixes how a single document is
> split, without introducing parent/child index units.

## Current Status Snapshot

`StructuralBlock`, `parse_structural_blocks()`, page-marker-aware heading
helpers, valid-table detection, and `split_markdown_table()` are implemented
and tested. They support the profiler and quality gate today. `RAG_CHUNK_STRATEGY`,
`RAG_CHUNK_MAX_HARD_SIZE`, the complete structural splitter, `section_path` and
`block_type` columns, ingestion integration, and measured rollout remain
pending.

## 1. Objective
Replace naive character-window splitting (`RAG_CHUNK_SIZE=1000`, `RAG_CHUNK_OVERLAP=150`) with a structure-aware splitter that preserves Markdown headings, fenced code blocks, and pipe tables—preventing broken tables and split code snippets from Docling PDF/image extractions and Markdown files.

---

## 2. Problem & Design Principles
Docling outputs clean Markdown containing `#` section headings, fenced code blocks, and `| col1 | col2 |` tables. Naive character chunking cuts mid-row or mid-function, stripping column headers and context before `nomic-embed-text` embeds the chunk.

The current splitter is `chunk_text()` in
`src/duckdb_knowledge_base/chunking.py`. It is a pure character window with a
fixed overlap and no notion of document structure.

### Core Rules
1. **Heading Hierarchy Tracking:** Track active `#`, `##`, and `###` headings as a breadcrumb path (e.g., `Setup with Docker > Use the CLI with Docker`) attached to every child block.
2. **Atomic Code & Callout Blocks:** Never split inside fenced code blocks unless a single block exceeds `RAG_CHUNK_MAX_HARD_SIZE` (e.g., `2000` chars).
3. **Header-Preserving Table Splitting:** When a Markdown table exceeds `RAG_CHUNK_SIZE`, split between rows—never mid-row—and automatically prepend the table header (`| H1 | H2 |` + `| --- | --- |`) to every continuation chunk.
4. **Semantic Paragraph Boundaries:** Split prose on a blank line, then on a single
   newline, then on sentence boundaries before falling back to character splits.

> **Correction applied after implementation.** Rule 1's heading tracker must
> **not** treat the synthetic `## Page N` marker as a heading. The PDF
> backends emit one per page, so the 315-page DuckDB book has 316 markdown
> headings of which **315 are page markers** and exactly one is a real heading.
> Counting them makes every chunk's section context read `Page 42`, which is
> meaningless and dominates the contextual header.
>
> Rule 3's table detection must **require a valid separator row**. The
> PyMuPDF backend splits a rendered table row into one column per line:
>
> ```text
> '┌─────────────────┬───────────────────────────────┐'
> '│Country'
> '| Region'
> '| Population │'
> '│---'
> '| ---'
> ```
>
> Those runs contain `|` but no separator row, so they are mangled column
> fragments, not tables. A pipe block only counts as a table when it has a
> header row followed by a separator row. Measured across the corpus, four of
> four sampled documents have **no** valid Markdown table under the PyMuPDF
> backend, so this plan's table splitting has no input there; it is meaningful
> for the Docling backend's output.

---

## 3. Configuration Additions (`.env.example`)
```env
RAG_CHUNK_STRATEGY=structural        # Options: structural | fixed
RAG_CHUNK_SIZE=1000                  # Target soft character limit
RAG_CHUNK_OVERLAP=150                # Overlap applied to prose blocks only
RAG_CHUNK_MAX_HARD_SIZE=2000         # Hard ceiling for oversized atomic tables/code blocks
```

`RAG_CHUNK_STRATEGY` is a new setting. `Settings` in
`src/duckdb_knowledge_base/config.py` must gain the field, and `fixed` must
remain the default so the recorded baseline stays comparable until the strategy
is measured.

---

## 4. Chunker Architecture (`src/duckdb_knowledge_base/chunking.py`)

### Block Parser & State Machine
Parse incoming document text into typed `StructuralBlock` objects before assembling chunks:
* `HEADING`: Updates the active heading stack (`h1`, `h2`, `h3`).
* `TABLE`: Captures consecutive lines starting/ending with `|`, extracting `header_lines = lines[:2]` and `row_lines = lines[2:]`.
* `CODE`: Captures everything between opening and closing ```` ``` ```` fences.
* `PROSE`: Standard paragraphs and bullet lists.

### Table Splitting Logic
```python
def split_markdown_table(
    table_lines: list[str],
    max_chars: int,
    heading_prefix: str = "",
) -> list[str]:
    if len(table_lines) <= 2:
        return ["\n".join(table_lines)]

    header = "\n".join(table_lines[:2])
    base_prefix = f"{heading_prefix}\n\n{header}" if heading_prefix else header
    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(base_prefix)

    for row in table_lines[2:]:
        row_cost = len(row) + 1
        if current_rows and (current_len + row_cost > max_chars):
            chunks.append(base_prefix + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(base_prefix) + row_cost
        else:
            current_rows.append(row)
            current_len += row_cost

    if current_rows:
        chunks.append(base_prefix + "\n" + "\n".join(current_rows))

    return chunks
```

---

## 5. DuckDB Metadata Enrichment
Add two optional metadata columns to the `chunks` table:
* `section_path VARCHAR`: Stores `"Setup > Configuration"` for display in Streamlit citations and contextual headers.
* `block_type VARCHAR`: Stores `"prose"`, `"table"`, `"code"`, or `"mixed"` for retrieval diagnostics.

`ALTER TABLE chunks ADD COLUMN IF NOT EXISTS ...` is supported by DuckDB
2.0.1 and was verified against the pinned version. Because `ChunkStore` already
records `embedding_dimensions` and `embedding_model` in `rag_metadata` and
refuses to open a database whose metadata disagrees with the current run, the
chunk strategy must be recorded the same way: store the active strategy in
`rag_metadata` and require an offline rebuild when it changes, exactly as
[plan 08](./08-parent-child-contextual-chunking-plan.md) requires for its own
storage change.

> **Note:** The `chunks` table has no `documents` table and no `doc_id`
> column. Do not introduce one for this plan. Chunk provenance is carried by the
> `source` column.
>
> **Interaction with [plan 14](./14-markdown-buffer-profiler-audit-plan.md).**
> Plan 14 supplies per-document chunk geometry from its profiling agent. Its
> `TABLE_CENTRIC` profile uses a `parent_size` of `2500`, which exceeds this
> plan's `RAG_CHUNK_MAX_HARD_SIZE` default of `2000`. The reconciliation: an
> atomic table or code block that exceeds the hard ceiling stays atomic and
> the parent holding it may exceed `parent_size` up to that ceiling, rather
> than being split mid-table. Plan 14 reuses this plan's `StructuralBlock`
> parser and `split_markdown_table()` instead of adding a second Markdown
> parser.

---

## 6. Verification & Testing (`tests/test_structural_chunker.py`)
1. **Large Table Test:** Feed a 40-row Markdown configuration table and assert every resulting chunk contains the header row and zero truncated pipe rows.
2. **Fenced Code Block Test:** Feed a Python snippet under 1,000 chars surrounded by prose and assert the code block remains intact in a single chunk.
3. **A/B Retrieval Check:** Re-ingest the corpus with `RAG_CHUNK_STRATEGY=structural` and compare `evaluate-multi-hop` scores against `RAG_CHUNK_STRATEGY=fixed` using `benchmark-diff` against the Phase 1 baseline.

---

## 7. Implementation Milestones
1. **Milestone 1 (partially delivered):** Implement the complete structural
   splitter and wire it behind `RAG_CHUNK_STRATEGY`. The parser and
   header-preserving table helper already exist.
2. **Milestone 2:** Add `section_path` and `block_type` columns to the DuckDB `chunks` schema, record the active strategy in `rag_metadata`, and wire it into `ingest`.
3. **Milestone 3:** Add unit tests for the complete chunker under tables, code
   blocks, and nested headings, then benchmark against `multi-hop-corpus.json`
   with `benchmark-diff`.
