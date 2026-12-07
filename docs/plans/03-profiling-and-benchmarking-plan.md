# Profiling & A/B Benchmarking Implementation Plan (`telemetry.py` + `benchmark-diff`)

> **Roadmap:** This plan is delivered in
> [Roadmap Phase 1 (instrument ingestion and retrieval)](../roadmap.md) even
> though it is numbered last. It supplies the baseline and comparison tooling
> that every other implementation plan is measured against.

## Overview
This plan adds stage-level latency timers, DuckDB memory/disk footprint capture, and a `benchmark-diff` CLI comparison command to `duckdb-knowledge-base`. It integrates directly with your existing `evaluate-multi-hop` and `evaluate-chat` commands so you can measure each upgrade (GraphRAG, ONNX reranking, semantic caching, incremental ingestion, parent-child chunking) via isolated A/B ablation runs.

---

## 1. Stage-Level Telemetry Collector (`src/duckdb_knowledge_base/telemetry.py`)

Create a lightweight, thread-safe telemetry collector using `time.perf_counter()` and DuckDB's `duckdb_memory()` system table.

```python
from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Generator
import duckdb


@dataclass
class RunTelemetry:
    stage_ms: dict[str, float] = field(default_factory=dict)
    counters: dict[str, int | float | bool] = field(default_factory=dict)
    duckdb_memory_mb: dict[str, float] = field(default_factory=dict)
    db_file_mb: float = 0.0

    @contextlib.contextmanager
    def measure(self, stage: str) -> Generator[None, None, None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.stage_ms[stage] = round(self.stage_ms.get(stage, 0.0) + elapsed_ms, 2)

    def record_counter(self, key: str, value: int | float | bool) -> None:
        self.counters[key] = value

    def capture_duckdb_stats(self, conn: duckdb.DuckDBPyConnection, db_path: str) -> None:
        rows = conn.execute(
            "SELECT tag, ROUND(memory_usage_bytes / (1024.0 * 1024.0), 2) AS mb FROM duckdb_memory()"
        ).fetchall()
        self.duckdb_memory_mb = {str(tag): float(mb) for tag, mb in rows}
        # The tags partition the allocator, so their sum is the total footprint.
        # Do not add a "TOTAL_MB" key into the same dict: it would be summed
        # again on the next capture and drift.
        self.duckdb_memory_mb["TOTAL_MB"] = round(
            sum(value for key, value in self.duckdb_memory_mb.items() if key != "TOTAL_MB"), 2
        )

        if os.path.exists(db_path):
            self.db_file_mb = round(os.path.getsize(db_path) / (1024.0 * 1024.0), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_ms": self.stage_ms,
            "counters": self.counters,
            "duckdb_memory_mb": self.duckdb_memory_mb,
            "db_file_mb": self.db_file_mb,
        }
```

### Standard Stage Names
Instrument both ingestion and retrieval using consistent keys:
* **Ingestion:** `parse_ms`, `chunk_ms`, `embed_ms`, `graph_extract_ms`, `duckdb_write_ms`
* **Query / Retrieval:** `cache_lookup_ms`, `query_embed_ms`, `vector_fts_ms`, `graph_traverse_ms`, `rerank_ms`, `llm_generate_ms`
* **Counters:** `cache_hit`, `candidate_count`, `final_context_chars`, `graph_nodes_traversed`

> **Stage names added by
> [plan 14](./14-markdown-buffer-profiler-audit-plan.md).** Its extraction stage
> records `extract_ms` and its profiling agent records `profile_ms`. Both are
> ingestion-side names and must be added to `INGESTION_STAGES` in
> `src/duckdb_knowledge_base/telemetry.py`. The persisted `extraction_ms` and
> `ingestion_ms` columns are DuckDB aggregations, not telemetry stage names.
> Plan 14's settings (`RAG_MARKDOWN_DIR`, `RAG_AGENT_MODE`,
> `RAG_OCR_LANGUAGES`, `RAG_TABLE_MODE`) must also appear in
> `config_snapshot()` so every report stays self-describing.
>
> **Stage and settings added by
> [plan 15](./15-metadata-contextual-quality-gate-plan.md).** Its quality gate
> records `quality_gate_ms` as an ingestion-side stage name, and its settings
> (`RAG_QUALITY_GATE_MIN_SCORE`, `RAG_CONTEXTUAL_RETRIEVAL`,
> `RAG_DEFAULT_MIN_QUERY_QUALITY`, `RAG_METADATA_FILTER_ENABLED`) must appear
> in `config_snapshot()`. A filtered run and an unfiltered run are different
> measurements, so the filter state has to be visible in the report for the
> comparison to mean anything.

The retrieval stages map onto the existing `RAGPipeline.ask()` boundaries in
`src/duckdb_knowledge_base/rag.py`:

| Stage | Instrumented around |
| :--- | :--- |
| `query_embed_ms` | `self._query_embedder.embed_query(...)` |
| `vector_fts_ms` | `self._retriever.search_with_ids(...)` |
| `rerank_ms` | the future rerank stage (plan 07) |
| `cache_lookup_ms` | the future semantic cache lookup (plan 06) |
| `graph_traverse_ms` | the future graph traversal (plan 10) |
| `llm_generate_ms` | `self._answer_generator.generate_answer(...)` |

`rag.py` currently assembles the context inline in `ask()`. Extract that
assembly into a small helper so `final_context_chars` can be recorded without
duplicating the join logic.

---

## 2. Wiring Telemetry into Ingestion & Evaluation Harnesses

### A. Instrument `ingest`
`ingest_folder()` in `src/duckdb_knowledge_base/ingestion.py` already separates
parsing, chunking, embedding, and the DuckDB write, so instrument those
boundaries directly. Use the existing module names rather than inventing
`parse_documents` / `chunk_documents` / `embed_chunks` / `save_to_duckdb`:

```python
# inside ingest_folder(), around the existing staged pipeline
telemetry = RunTelemetry()
with telemetry.measure("parse_ms"):
    markdown = document_extractor.extract(filepath)
with telemetry.measure("chunk_ms"):
    chunks = chunk_text(markdown, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
with telemetry.measure("embed_ms"):
    embeddings = document_embedder.embed_documents(texts)
with telemetry.measure("duckdb_write_ms"):
    store.replace_folder(replacements, retained_sources)
telemetry.capture_duckdb_stats(connection, str(settings.database_path))
```

`duckdb_memory()` requires no extra extension on DuckDB 2.0.1, but the `vss`
extension must already be loaded for the HNSW index to exist. `ChunkStore` loads
`vss` and `fts` in its constructor, so capture the stats after the store is
open.

### B. Instrument `evaluate-multi-hop` and `evaluate-chat`
Attach `telemetry.to_dict()` to each evaluated test case and aggregate summary percentiles (`p50`, `p95`, `mean`) at the top level of the evaluation JSON report:
* **Per-Case Output:** Include `telemetry` alongside `question`, `answer`, `retrieved_chunk_ids`, and `score`.
* **Top-Level Summary:** Compute `p50_total_ms`, `p95_total_ms`, `p50_retrieval_only_ms` (excluding `llm_generate_ms`), `peak_duckdb_mb`, and `db_file_mb`.
* **Config Snapshot:** Embed active feature flags inside the report metadata so
  every JSON artifact is self-describing. Only `RAG_MULTI_HOP_ENABLED` and
  `RAG_REWRITE_ENABLED` exist today; `RAG_GRAPH_ENABLED` (plan 10),
  `RAG_RERANK_ENABLED` (plan 07), and `RAG_CACHE_ENABLED` (plan 06) are
  introduced by later plans and must be added to `Settings` and `.env.example`
  before they can be reported. Always include `OLLAMA_CHAT_MODEL`,
  `OLLAMA_EMBED_MODEL`, `EMBEDDING_DIMENSIONS`, and `RAG_TOP_K`.

---

## 3. CLI `benchmark-diff` Reporter (`src/duckdb_knowledge_base/benchmark_diff.py`)

Add a CLI subcommand (`uv run duckdb-knowledge-base benchmark-diff baseline.json candidate.json`) that compares two evaluation JSON outputs and prints a Markdown delta table.

```python
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

# The CLI prints two different report shapes:
#   evaluate-multi-hop -> flat top level with "single_hop_cases" / "two_hop_cases"
#   evaluate-chat       -> nested "baseline" / "contextualized" with "cases"
# Both must be reduced to a flat list of case dicts that carry a telemetry block.


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def _iter_case_lists(report: dict[str, Any]):
    """Yield every per-case list present in either report shape."""
    if "single_hop_cases" in report or "two_hop_cases" in report:
        for key in ("single_hop_cases", "two_hop_cases"):
            cases = report.get(key)
            if isinstance(cases, list):
                yield cases
        return
    for key in ("baseline", "contextualized"):
        section = report.get(key)
        if isinstance(section, dict):
            cases = section.get("cases")
            if isinstance(cases, list):
                yield cases


def summarize_run(report: dict[str, Any]) -> dict[str, float]:
    cases: list[dict[str, Any]] = []
    for case_list in _iter_case_lists(report):
        cases.extend(case for case in case_list if isinstance(case, dict))

    total_ms: list[float] = []
    retrieval_ms: list[float] = []
    scores: list[float] = []

    for case in cases:
        stage_ms = case.get("telemetry", {}).get("stage_ms", {})
        llm = float(stage_ms.get("llm_generate_ms", 0.0))
        total = sum(float(value) for value in stage_ms.values())
        total_ms.append(total)
        retrieval_ms.append(max(0.0, total - llm))
        if "score" in case:
            scores.append(float(case["score"]))

    summary = report.get("summary", {})
    sys_mem = float(summary.get("peak_duckdb_mb", 0.0))
    db_mb = float(summary.get("db_file_mb", 0.0))

    return {
        "mean_score": round(statistics.mean(scores), 4) if scores else 0.0,
        "p50_total_ms": _percentile(total_ms, 50),
        "p95_total_ms": _percentile(total_ms, 95),
        "p50_retrieval_ms": _percentile(retrieval_ms, 50),
        "peak_duckdb_mb": sys_mem,
        "db_file_mb": db_mb,
    }


def format_diff_markdown(base_path: str, cand_path: str) -> str:
    base = summarize_run(json.loads(Path(base_path).read_text(encoding="utf-8")))
    cand = summarize_run(json.loads(Path(cand_path).read_text(encoding="utf-8")))

    lines = [
        "| Metric | Baseline | Candidate | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for key in base:
        b_val = base[key]
        c_val = cand[key]
        diff = round(c_val - b_val, 4)
        sign = "+" if diff > 0 else ""
        lines.append(f"| `{key}` | {b_val} | {c_val} | {sign}{diff} |")

    return "\n".join(lines)
```

> **Note:** The existing evaluation JSON has no per-case `score` field. `score` is
> only present once the measurement work adds it, so `mean_score` reports `0.0`
> until then. Prefer the existing `recall_at_k` and `reciprocal_rank` metrics,
> which live in the report's `metrics` block, when comparing runs.

---

## 4. A/B Ablation Workflow & Pass Criteria

### Step 1: Record Clean Baseline
Pin the model and retrieval settings that the comparison depends on. The
current provider does not expose a `temperature` setting, so pin only what is
actually configurable today (`OLLAMA_CHAT_MODEL`, `RAG_TOP_K`, and the
embedding model). Note that `evaluate-multi-hop` prints the whole JSON report
to stdout, so redirect it to a file:
```bash
mkdir -p benchmarks
OLLAMA_CHAT_MODEL=qwen2.5:3b RAG_TOP_K=6 \
RAG_GRAPH_ENABLED=false RAG_RERANK_ENABLED=false RAG_CACHE_ENABLED=false \
RAG_MULTI_HOP_ENABLED=false RAG_REWRITE_ENABLED=false \
  uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json > benchmarks/baseline.json
```

> **Add a `--output` flag to the evaluation commands** so reports can be written
> directly to a file instead of relying on shell redirection. This also keeps
> the JSON artifact free of any stray log output.

### Step 2: Run Single-Feature Ablations
Enable **one feature flag at a time** so latency and memory shifts are attributable to a single change:
```bash
# Example: Evaluate ONNX Cross-Encoder Reranker (requires plan 07 first)
RAG_RERANK_ENABLED=true \
  uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json > benchmarks/rerank.json

# Compare against baseline
uv run duckdb-knowledge-base benchmark-diff benchmarks/baseline.json benchmarks/rerank.json
```

### Step 3: Target Guardrails for CPU Execution
| Upgrade | Latency Budget | Memory / Disk Budget | Quality Gate |
| :--- | :--- | :--- | :--- |
| **Incremental SHA-256** | `>90%` reduction on unchanged re-ingest | Zero net growth on unchanged files | 100% chunk/document row parity |
| **Semantic Query Cache** | `<50 ms` total latency on cache hits | `<50 MB` additional HNSW index size | `0%` false-positive answers (`sim >= 0.96`) |
| **ONNX Cross-Encoder** | `rerank_ms < 250 ms` for 24 candidates | `<350 MB` RSS overhead | Positive delta on `mean_score` / Recall@6 |
| **Parent-Child Chunking** | `query_embed_ms` unchanged | `<1.5x` `db_file_mb` | Fewer truncated multi-sentence answers |
| **GraphRAG (`duckpgq`)** | `graph_traverse_ms < 100 ms` | Total RAM stays below `DUCKDB_MEMORY_LIMIT=4GB` | Positive delta on multi-hop corpus accuracy |

---

## 5. Implementation Milestones
1. **Milestone 1:** Add `src/duckdb_knowledge_base/telemetry.py` and unit tests verifying stage accumulation and `duckdb_memory()` extraction.
2. **Milestone 2:** Instrument `ingest`, `ask`, `evaluate-multi-hop`, and `evaluate-chat` to emit stage timings and active `.env` flag metadata in evaluation JSON outputs.
3. **Milestone 3:** Register `benchmark-diff` in `src/duckdb_knowledge_base/cli.py` (the entry point declared in `pyproject.toml` as `duckdb-knowledge-base = "duckdb_knowledge_base.cli:main"`) and save `benchmarks/baseline.json` before merging any feature branch.

> **Dependency note:** `benchmark-diff` compares two evaluation reports, so
> Milestone 2 must land first. The `duckdb_memory()` system table and the
> `vss` extension are verified working on DuckDB 2.0.1 (the pinned version).

---

## 6. Implementation Status

All three milestones are implemented.

### Milestone 1 — telemetry collector

`src/duckdb_knowledge_base/telemetry.py` provides `RunTelemetry`, a thread-safe
collector with a `measure(stage)` context manager, a `record_counter()` helper,
`capture_duckdb_stats()` for the `duckdb_memory()` breakdown and database file
size, and `merge()` for combining collectors. `to_dict()` derives `TOTAL_MB`
during serialization so repeated captures cannot double-count the total.
`percentile()` uses linear interpolation, and `config_snapshot()` records the
models, chunking settings, and feature flags of a run.

### Milestone 2 — instrumentation

- **Retrieval** (`rag.py`): `query_embed_ms`, `vector_fts_ms`, `evidence_gap_ms`,
  and `llm_generate_ms` are timed around the existing `RAGPipeline.ask()`
  boundaries. `candidate_count` and `final_context_chars` are recorded as
  counters. Context assembly moved into `_assemble_context()` so the counter
  does not duplicate the join logic.
- **Ingestion** (`ingestion.py`): `parse_ms`, `chunk_ms`, `embed_ms`, and
  `duckdb_write_ms` are timed in both the staged-replacement path and the
  legacy fallback path. `ingest_folder()` accepts an optional `RunTelemetry`.
- **Evaluation** (`evaluation.py`, `cli.py`): each case carries a `telemetry`
  block. Reports carry a `summary` block with `p50_total_ms`, `p95_total_ms`,
  `mean_total_ms`, `p50_retrieval_ms`, `p95_retrieval_ms`, `peak_duckdb_mb`, and
  `db_file_mb`, plus a `config` snapshot. `evaluate-multi-hop` and
  `evaluate-chat` accept `--output` so reports are written directly to a file
  instead of relying on shell redirection.

### Milestone 3 — `benchmark-diff`

`src/duckdb_knowledge_base/benchmark_diff.py` reduces both report shapes (the
flat `single_hop_cases` / `two_hop_cases` list and the nested `baseline` /
`contextualized` sections) to a flat case list, then prints a Markdown delta
table for quality, latency, and memory metrics. The command is registered in
`build_parser()` in `src/duckdb_knowledge_base/cli.py`.

> **Note:** The evaluation JSON has no per-case `score` field, so `mean_score`
> reports `0.0` until one is added. Prefer the existing `recall_at_k` and
> `reciprocal_rank` metrics, which are read from the report's `metrics` block.

---

## 7. Deviations From the Plan

- **`percentile()` uses linear interpolation** rather than nearest-rank
  indexing, so the reported median of an even-sized sample is the midpoint of
  the two central values.
- **`TOTAL_MB` is derived in `to_dict()`** instead of being stored inside
  `duckdb_memory_mb`. Storing it would have made the next capture sum the
  total twice and drift.
- **Stage names `rewrite_ms` and `evidence_gap_ms` were added.** Query rewriting
  and evidence-gap detection are existing optional stages, and leaving them
  unmeasured would have hidden their latency inside the total.
- **`benchmark-diff` also reports `recall_at_k` and `reciprocal_rank`**, which
  are the quality metrics the roadmap guardrails actually reference.
- **`RAG_GRAPH_ENABLED`, `RAG_RERANK_ENABLED`, and `RAG_CACHE_ENABLED` are not
  added to `Settings` yet.** They belong to later plans (10, 07, and 06). The
  config snapshot lists them under `reserved_feature_flags` as disabled so a
  reader can tell they were not silently ignored.
