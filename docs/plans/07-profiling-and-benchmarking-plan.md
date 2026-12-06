# Profiling & A/B Benchmarking Implementation Plan (`telemetry.py` + `benchmark-diff`)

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
        self.duckdb_memory_mb["TOTAL_MB"] = round(sum(self.duckdb_memory_mb.values()), 2)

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

---

## 2. Wiring Telemetry into Ingestion & Evaluation Harnesses

### A. Instrument `ingest`
Wrap the major phases inside your ingestion runner and call `telemetry.capture_duckdb_stats(conn, db_path)` right before closing the connection:
```python
telemetry = RunTelemetry()
with telemetry.measure("parse_ms"):
    docs = parse_documents(ingest_dir)
with telemetry.measure("chunk_ms"):
    chunks = chunk_documents(docs)
with telemetry.measure("embed_ms"):
    embeddings = embed_chunks(chunks)
with telemetry.measure("duckdb_write_ms"):
    save_to_duckdb(conn, chunks, embeddings)
telemetry.capture_duckdb_stats(conn, db_path)
```

### B. Instrument `evaluate-multi-hop` and `evaluate-chat`
Attach `telemetry.to_dict()` to each evaluated test case and aggregate summary percentiles (`p50`, `p95`, `mean`) at the top level of the evaluation JSON report:
* **Per-Case Output:** Include `telemetry` alongside `question`, `answer`, `retrieved_chunk_ids`, and `score`.
* **Top-Level Summary:** Compute `p50_total_ms`, `p95_total_ms`, `p50_retrieval_only_ms` (excluding `llm_generate_ms`), `peak_duckdb_mb`, and `db_file_mb`.
* **Config Snapshot:** Embed active feature flags (`RAG_GRAPH_ENABLED`, `RAG_RERANK_ENABLED`, `RAG_CACHE_ENABLED`, `RAG_MULTI_HOP_ENABLED`, `OLLAMA_CHAT_MODEL`, `RAG_TOP_K`) inside the report metadata so every JSON artifact is self-describing.

---

## 3. CLI `benchmark-diff` Reporter (`src/duckdb_knowledge_base/benchmark_diff.py`)

Add a CLI subcommand (`uv run duckdb-knowledge-base benchmark-diff baseline.json candidate.json`) that compares two evaluation JSON outputs and prints a Markdown delta table.

```python
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def summarize_run(report: dict[str, Any]) -> dict[str, float]:
    cases = report.get("cases", [])
    total_ms = []
    retrieval_ms = []
    scores = []

    for c in cases:
        t = c.get("telemetry", {}).get("stage_ms", {})
        llm = t.get("llm_generate_ms", 0.0)
        tot = sum(t.values())
        total_ms.append(tot)
        retrieval_ms.append(max(0.0, tot - llm))
        if "score" in c:
            scores.append(float(c["score"]))

    sys_mem = report.get("summary", {}).get("peak_duckdb_mb", 0.0)
    db_mb = report.get("summary", {}).get("db_file_mb", 0.0)

    return {
        "mean_score": round(statistics.mean(scores), 4) if scores else 0.0,
        "p50_total_ms": _percentile(total_ms, 50),
        "p95_total_ms": _percentile(total_ms, 95),
        "p50_retrieval_ms": _percentile(retrieval_ms, 50),
        "peak_duckdb_mb": float(sys_mem),
        "db_file_mb": float(db_mb),
    }


def format_diff_markdown(base_path: str, cand_path: str) -> str:
    base = summarize_run(json.loads(Path(base_path).read_text()))
    cand = summarize_run(json.loads(Path(cand_path).read_text()))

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

---

## 4. A/B Ablation Workflow & Pass Criteria

### Step 1: Record Clean Baseline
Pin `OLLAMA_CHAT_MODEL=qwen2.5:3b`, `temperature=0`, and `RAG_TOP_K=6`:
```bash
mkdir -p benchmarks
RAG_GRAPH_ENABLED=false RAG_RERANK_ENABLED=false RAG_CACHE_ENABLED=false \
  uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json > benchmarks/baseline.json
```

### Step 2: Run Single-Feature Ablations
Enable **one feature flag at a time** so latency and memory shifts are attributable to a single change:
```bash
# Example: Evaluate ONNX Cross-Encoder Reranker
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
3. **Milestone 3:** Register `benchmark-diff` in your CLI entrypoint (`cli.py` / `main.py`) and save `benchmarks/baseline.json` before merging any feature branch.
