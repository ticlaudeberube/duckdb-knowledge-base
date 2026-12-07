# Implementation Plan: Golden Evaluation Corpus & Automated CI Regression Gate

> **Roadmap:** This plan contributes to
> [Roadmap Phase 14 (polish and maintain)](../roadmap.md), which requires
> keeping the recorded baseline and benchmark artifacts current, and to the
> Phase 1 guardrails in
> [Roadmap Phase 1 (instrument ingestion and retrieval)](../roadmap.md). It
> turns the manual `benchmark-diff` workflow into an automated gate.

## 1. Objective
Establish a deterministic, version-controlled golden evaluation corpus and automated CI regression gate for `duckdb-knowledge-base`. This ensures that changes to chunking, hybrid retrieval weights, reranking, or GraphRAG never silently degrade retrieval recall or latency.

---

## 2. Repository Additions
```text
tests/
├── fixtures/
│   └── golden_corpus/
│       ├── 01_architecture_overview.md
│       ├── 02_ingestion_pipeline.md
│       ├── 03_retrieval_and_scoring.md
│       ├── 04_deployment_and_docker.md
│       └── golden_questions.json
├── test_regression_gate.py
.github/
└── workflows/
    └── retrieval-regression.yml
```

---

## 3. Golden Corpus & Ground-Truth Schema (`golden_questions.json`)
Create 20–30 curated single-hop and multi-hop questions mapped to exact source filenames and expected key evidence substrings so retrieval quality can be verified deterministically—even without running a slow LLM generation pass in CI.

```json
{
  "version": "1.0.0",
  "cases": [
    {
      "id": "gh-01",
      "type": "single_hop",
      "question": "Which embedding model and vector dimensions are used by default?",
      "expected_sources": ["01_architecture_overview.md"],
      "required_snippets": ["nomic-embed-text", "768"],
      "expected_answer_keywords": ["nomic-embed-text", "768"]
    },
    {
      "id": "gh-02",
      "type": "multi_hop",
      "question": "How does Docker Compose connect to Ollama on macOS, and what memory limit is configured by default?",
      "expected_sources": ["04_deployment_and_docker.md", "01_architecture_overview.md"],
      "required_snippets": ["host.docker.internal", "4GB"],
      "expected_answer_keywords": ["host.docker.internal", "4GB"]
    }
  ]
}
```

---

## 4. Retrieval-Only CI Mode (`--retrieval-only`)
In CI runners without GPUs, running `qwen2.5:3b` across 25 multi-hop queries can take several minutes. Extend `evaluate-multi-hop` and `evaluate-chat` with a `--retrieval-only` flag:

1. **Deterministic Embedding Option:** Support a lightweight local/mock deterministic embedder or cached golden embeddings (`RAG_CI_EMBED_MODE=deterministic`) so `pytest` runs in `< 5 seconds` without external network calls.
2. **Metrics Computed Per Case:**
   * **Source Recall@K:** Fraction of `expected_sources` present in top-`K` retrieved chunks.
   * **Snippet Hit Rate:** Fraction of `required_snippets` found across the retrieved top-`K` context window.
   * **Mean Reciprocal Rank (MRR):** Rank position of the first matching expected source.
   * **Retrieval Latency (`p50`, `p95`):** Milliseconds spent in DuckDB HNSW + BM25 + optional reranker/graph traversal.

> **Deterministic profiling.** If
> [plan 14](./14-markdown-buffer-profiler-audit-plan.md) is in place, the CI
> workflow must pin `RAG_AGENT_MODE=heuristic`. Its `llm` mode calls
> `OLLAMA_CHAT_MODEL` per document, which is neither available nor
> reproducible in CI, so the golden baseline would drift. The agent mode must
> also be recorded in the evaluation report's configuration snapshot.
>
> **Deterministic quality gate.** If
> [plan 15](./15-metadata-contextual-quality-gate-plan.md) is in place, its
> quality gate is pure text analysis with no model call, so it is
> deterministic in CI and needs no special handling. Its *contextual summary*
> stage does call the model, so the CI workflow must pin
> `RAG_CONTEXTUAL_RETRIEVAL=off`. The golden baseline must be recorded with the
> same filter settings that the gate run uses, because a filtered run is not
> comparable to an unfiltered one.

---

## 5. Automated Regression Thresholds (`tests/test_regression_gate.py`)
Write a `pytest` gate that ingests `tests/fixtures/golden_corpus/`, executes `--retrieval-only` evaluation, and compares results against `tests/fixtures/golden_baseline.json`:

```python
import json
from pathlib import Path
import pytest

BASELINE_PATH = Path("tests/fixtures/golden_baseline.json")
MAX_RECALL_DROP = 0.02  # Fail if Recall@6 drops by more than 2%
MAX_MRR_DROP = 0.03  # Fail if MRR drops by more than 3%


def test_retrieval_regression_gate(run_golden_eval):
    baseline = json.loads(BASELINE_PATH.read_text())
    current = run_golden_eval(corpus_dir="tests/fixtures/golden_corpus", top_k=6)

    assert (
        current["metrics"]["recall_at_k"] >= baseline["metrics"]["recall_at_k"] - MAX_RECALL_DROP
    ), (
        f"Recall@6 regressed: {current['metrics']['recall_at_k']:.3f} < {baseline['metrics']['recall_at_k']:.3f}"
    )
    assert current["metrics"]["mrr"] >= baseline["metrics"]["mrr"] - MAX_MRR_DROP, (
        f"MRR regressed: {current['metrics']['mrr']:.3f} < {baseline['metrics']['mrr']:.3f}"
    )
```

---

## 6. GitHub Actions Workflow (`.github/workflows/retrieval-regression.yml`)
Run the gate automatically on pull requests modifying `src/duckdb_knowledge_base/`:

```yaml
name: Retrieval Regression Gate
on:
  pull_request:
    paths:
      - "src/duckdb_knowledge_base/**"
      - "tests/fixtures/golden_corpus/**"

jobs:
  regression-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v4
      - run: uv sync --frozen
      - run: uv run ruff check .
      - run: uv run pytest tests/test_regression_gate.py -v
```

---

## 7. Implementation Milestones
1. **Milestone 1:** Author 4–5 realistic Markdown documents in `tests/fixtures/golden_corpus/` and 25 single/multi-hop Q&A cases in `golden_questions.json`.
2. **Milestone 2:** Add `--retrieval-only` to `evaluate-multi-hop` to output Source Recall@K, Snippet Hit Rate, and MRR without requiring LLM generation.
3. **Milestone 3:** Generate `golden_baseline.json`, add `tests/test_regression_gate.py`, and enable `.github/workflows/retrieval-regression.yml`.
