# Extraction Backends, Markdown Buffers, Profiling & the Quality Gate

This guide describes how documents are extracted, how the reviewable Markdown
buffer is organised per backend, how the per-document chunk geometry is chosen,
and how the upstream quality gate decides which documents are indexed.

## 1. Two backends, two different texts

The application supports two PDF extraction backends. They are not
interchangeable, because they do not produce the same text:

| Backend | Platform | Output shape |
| --- | --- | --- |
| **Docling** | Docker / Linux | Clean Markdown: real `#` headings, pipe tables with separator rows, fenced code blocks |
| **PyMuPDF + Apple Vision OCR** | Direct macOS | Page-delimited plain text: the only headings are the synthetic `## Page N` markers, and rendered table rows are frequently split into one column per line |

A concrete sample of the PyMuPDF shape, for a table that renders as
`Country | Region | Population`:

```text
'┌─────────────────┬───────────────────────────────────┬────────────┐'
'│Country'
'| Region'
'| Population │'
'│---'
'| ---'
'| ---'
'│'
'│str'
'| str'
'| i64'
'│'
```

Two consequences run through the whole design:

* **A page marker is provenance, not structure.** Treating `## Page N` as a
  heading makes a 315-page book look like it has 315 headings.
* **A pipe character is not a table.** The lines above contain `|` but no
  separator row. They are mangled column fragments.

Both the profiling agent and the quality gate therefore reason about
structure through shared helpers in `chunking.py` —
`count_content_headings()`, `count_table_lines()`, and
`parse_structural_blocks()` — rather than by counting `#` or `|` characters.

## 2. Backend selection

`RAG_EXTRACT_BACKEND` accepts three values:

| Value | Behaviour |
| --- | --- |
| `auto` (default) | Prefer Docling when it is importable; fall back to PyMuPDF otherwise |
| `docling` | Require Docling. Fails at startup when it is unavailable |
| `pymupdf` | Always use PyMuPDF + Apple Vision OCR |

An explicit `docling` request **fails loudly** rather than silently
downgrading. The operator asked for specific output, and a different backend
would write a differently shaped buffer under the same name.

## 3. Per-backend Markdown buffers

```bash
uv run duckdb-knowledge-base extract
```

```text
Backend: PyMuPDF + Apple Vision OCR (Darwin)
Buffer: data/markdown/pymupdf
Extracted: 2 | Skipped: 14 | Failed: 0
```

Each backend writes into its own subdirectory under `RAG_MARKDOWN_DIR`:

```text
data/markdown/
├── docling/     # written by the Docling backend
└── pymupdf/     # written by the PyMuPDF backend
```

The `extracted_documents` table is keyed by `(source, backend)`:

```sql
CREATE TABLE IF NOT EXISTS extracted_documents (
    source VARCHAR NOT NULL,
    backend VARCHAR NOT NULL,
    md_path VARCHAR NOT NULL,
    source_sha256 VARCHAR NOT NULL,
    source_mtime_ns BIGINT NOT NULL,
    md_sha256 VARCHAR NOT NULL,
    table_count INTEGER NOT NULL DEFAULT 0,
    extraction_ms INTEGER NOT NULL DEFAULT 0,
    extracted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (source, backend)
);
```

A single-column key would let one backend's buffer silently overwrite the
other's, because the same source file produces different text under each.

### Incremental behaviour

An unchanged source is skipped: the recorded modification time still matches,
so the extractor is never called for it. Deleting a source removes its buffer
file and its bookkeeping row, so an orphaned buffer can never be indexed as if
it were a current document.

### Using the buffer as the indexing input

Set `RAG_MARKDOWN_BUFFER_ENABLED=true` to index from the buffer instead of
re-extracting. The buffer is then the unit a human can open in an editor,
correct, and re-index; a manual edit is picked up by the next `ingest`. Chain
both stages with `ingest --full`.

## 4. Profiling agent

`RAG_AGENT_MODE` selects how the per-document chunk geometry is chosen:

* `heuristic` (default) — inspects the document's own structure. No model
  call, fully deterministic, and therefore reproducible in CI.
* `llm` — asks the chat model to classify the document. An unparsable answer
  falls back to the heuristic result rather than failing the document.

| Profile | Detection rule | `parent_size` | `child_size` | `child_overlap` |
| :--- | :--- | ---: | ---: | ---: |
| `TABLE_CENTRIC` | ≥ 8 real tables and table lines > 15 % of non-empty lines | `2500` | `500` | `50` |
| `HIERARCHICAL` | ≥ 5 structural headings | `1500` | `300` | `50` |
| `DENSE_NARRATIVE` | fewer than 5 headings | `1200` | `300` | `75` |

The thresholds are relative to the document's own size, so they hold for a
four-page memo and a three-hundred-page book alike.

### Why the thresholds look like this

The first version of these rules used "lines containing `|` > 25 %" and "5 or
more `#` headings". Measured against the real corpus, *every* document
classified as `HIERARCHICAL` and *no* document classified as `TABLE_CENTRIC`,
which made the agent a no-op on the entire corpus. The corrected rules use
`count_content_headings()` (which excludes page markers) and
`count_table_lines()` (which requires a separator row).

## 5. Markdown clean-up pipeline (`clean_and_merge_markdown`)

Every buffer file is passed through a deterministic, idempotent cleaner in
`src/duckdb_knowledge_base/extraction.py`. No LLM rewriting is used — the
cleaner is lossless by design (it never paraphrases, summarizes, or
reorders) so the `md_sha256` recorded in `extracted_documents` stays
reproducible and incremental ingestion remains exact.

Order matters; each pass assumes the previous one ran:

| # | Pass | What it fixes | Why it matters for retrieval |
| --- | --- | --- | --- |
| 1 | Unicode NFC; `\xa0` → space; soft hyphen (`U+00AD`) removed | NBSP/soft-hyphen noise from PDF text layers | Soft hyphens split words into unsearchable fragments |
| 2 | Running header/footer strip (explicit pattern list) + folio-only line drop | `These materials are © … strictly prohibited.`, `CHAPTER 1 … 3`, page folios | ~110 identical chars per page otherwise straddle chunk boundaries and crowd top-k |
| 3 | Page-marker de-duplication; all-identical markers renumbered by occurrence | Every page labelled `## Page 1` (pymupdf4llm metadata-shape bug) | Every chunk got `page_number=1`; provenance was wrong everywhere |
| 4 | Dehyphenation (line-break + space forms), compound allowlist (`end-to-end`, `AI-powered`, …) | `revolu- tionizing`, `organ­ization` | Broken words tokenize as two rare fragments; neither dense nor BM25 matches the full word |
| 5 | Inline markup unwrap (`<sup>`, `<u>`, `~~…~~`, `<br>`), `»` bullet glyph removal, space-before-punctuation fix | `- **»**<sup>…</sup>`, `` `permissions` . `` | Junk tokens enter both the embedding input and the FTS index |
| 6 | Heading de-marking and depth cap at H4; TOC dot-leader strip (`.... 1`) | `###### **<u>Table of Contents</u>**`, `\|INTRODUCTION.... 1\|` | Uncapped `######` breaks `heading_stack()` nesting; dot-leaders inflate `count_table_lines()` and misclassify the profiler as `TABLE_CENTRIC` |
| 7 | Cross-page table merge; mid-table separator-row drop; trailing-space trim; 3+ blank lines collapsed to one | Repeated table header after a page break; lone `\|---\|` mid-table | Invalid tables lose row alignment in both chunking and the quality gate |

The table merge keeps the pre-existing behaviour (repeated-header removal)
and adds the mid-table separator drop: only the row directly under the
header is a valid separator, so a separator orphaned by a page break
would otherwise make the merged block invalid.

### Corpus audit (what was found)

Audit of `data/markdown/pymupdf/` (15 buffers; 9 extracted, 6 skipped
unchanged; Docling buffer empty on macOS). The dominant artefacts, using
`the-data-intelligence-platform-for-dummies-...pdf.md` as the exemplar:

* Synthetic page markers collapsed to `## Page 1` for every page —
  root cause was `_chunk_page()` only handling dict-style metadata.
* Publisher boilerplate repeated on (nearly) every page.
* Soft hyphens inside words (`organ­ization`) and space hyphenation
  (`revolu- revolutionizing`).
* `<sup>`/`<u>`/strikethrough debris and `**»**` bullet glyphs.
* Headings at `######` with embedded markup.
* A single-column TOC "table" of 40+ dot-leader rows.

After the cleaner, re-run:

```bash
uv run duckdb-knowledge-base extract --force   # md_sha256 changes
uv run duckdb-knowledge-base ingest --full     # rebuild chunks/embeddings
```

to propagate the repaired text into `chunks`, HNSW and FTS.

## 6. Quality gate

`RAG_QUALITY_GATE_ENABLED` (default `false`) turns on an upstream gate that
scores each document before it is chunked or embedded. A quarantined document
keeps its metadata row with `review_status = 'NEEDS_REVIEW'` and
`is_active = FALSE`, contributes no chunks, and is listed for manual
correction.

The score starts at `1.0`:

| Penalty | Amount | Trigger |
| --- | ---: | :--- |
| Corruption | `0.30` | Corrupted characters above 2 % of the document |
| Severed table | `0.25` each | A pipe block with no separator row |
| Insufficient content | `0.50` | Fewer than 200 characters |
| Running-header/footer boilerplate | `0.20` | Boilerplate lines above 3 % of non-empty lines |
| Inline HTML debris | `0.15` | More than 10 tags per 10k chars |
| Hyphenation artefacts | `0.15` | More than 5 broken words per 10k chars |
| Duplicate page markers | `0.20` | More than half the markers repeat one page number |
| TOC dot-leader lines | `0.10` | More than 20 dot-leader lines |

### Corruption, not non-ASCII characters

The gate counts *corruption*: the Unicode replacement character (`U+FFFD`),
control characters other than tab/newline/carriage-return, and recognised
mojibake sequences.

It deliberately does **not** penalize the raw non-ASCII ratio. The measured
corpus is up to **4.2 % non-ASCII with zero replacement characters**, because
the PDF backends legitimately emit box-drawing characters for rendered table
borders and typographic punctuation. A non-ASCII ratio penalty would have
quarantined a perfectly clean document. Box-drawing characters are counted
and reported for the audit view, but never penalized.

The gate is pure text analysis: no model call, no network, and the same input
always produces the same score.

## 7. Related documents

* [Roadmap](./roadmap.md) — phase ordering and completion gates.
* [Plan 14](./plans/14-markdown-buffer-profiler-audit-plan.md) — the buffer,
  the profiling agent, and the audit view.
* [Plan 15](./plans/15-metadata-contextual-quality-gate-plan.md) — the quality
  gate and the metadata pre-filter.
* [Plan 12](./plans/12-structure-aware-chunker-plan.md) — the structural
  splitter that consumes the buffer.
