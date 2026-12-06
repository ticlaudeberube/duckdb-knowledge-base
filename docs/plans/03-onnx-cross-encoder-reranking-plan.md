# Implementation Plan: Local ONNX Cross-Encoder Reranking

**Target Repository:** `duckdb-knowledge-base`  
**Goal:** Improve answer precision and reduce hallucinations in `qwen2.5:3b` (4K context limit) by reranking hybrid HNSW + BM25 candidates with a fast, CPU-friendly local ONNX cross-encoder.

---

## 1. Architecture & Design Principles
* **Why Reranking Helps Here:** Bi-encoders (`nomic-embed-text`) embed queries and passages independently. A cross-encoder scores `(query, passage)` pairs jointly, resolving subtle keyword traps before stuffing `RAG_TOP_K=6` passages into `qwen2.5:3b`.
* **Zero PyTorch Bloat:** Use `fastembed` (ONNX Runtime backend) instead of `sentence-transformers` + `torch` to keep your Docker image lean (~150MB vs ~2.5GB) and fast on Intel/Apple Silicon CPUs.
* **Leverage Existing Candidate Multiplier:** Your repo already sets `RAG_RETRIEVAL_CANDIDATE_MULTIPLIER=4` (fetching `6 * 4 = 24` candidates). Reranking 24 short chunks takes ~80–150ms on CPU.

---

## 2. Dependencies & Docker Pre-Caching

### `pyproject.toml`
Add optional or core dependency:
```toml
dependencies = [
    # ... existing deps ...
    "fastembed>=0.4.0",
]
```

### `Dockerfile`
Pre-download the ONNX model weights during `docker build` so container runs never stall downloading from Hugging Face:
```dockerfile
RUN python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder(model_name='BAAI/bge-reranker-base')"
```

---

## 3. Retrieval Pipeline Integration (`src/duckdb_knowledge_base/retriever.py`)

### Step A: Lazy Singleton Reranker Loader
Initialize `TextCrossEncoder` once per process (Streamlit session or CLI run) to avoid reloading the ONNX session per query:

```python
from functools import lru_cache
from fastembed.rerank.cross_encoder import TextCrossEncoder

@lru_cache(maxsize=1)
def get_reranker(model_name: str) -> TextCrossEncoder:
    return TextCrossEncoder(model_name=model_name)
```

### Step B: Two-Stage Retrieval Flow
1. **Stage 1 (Broad Recall):** Fetch `top_k * RAG_RETRIEVAL_CANDIDATE_MULTIPLIER` (e.g., `24`) candidates via existing HNSW + BM25 Reciprocal Rank Fusion.
2. **Stage 2 (Cross-Encoder Scoring):** If `RAG_RERANK_ENABLED=true`:
   ```python
   reranker = get_reranker(config.rerank_model)
   passages = [c.text for c in candidates]
   scores = list(reranker.rerank(query, passages))
   for candidate, score in zip(candidates, scores):
       candidate.rerank_score = float(score)
   candidates.sort(key=lambda c: c.rerank_score, reverse=True)
   ```
3. **Stage 3 (Threshold & Top-K Cut):** Optionally filter out candidates below `RAG_RERANK_MIN_SCORE` (e.g., `-2.0` logits or normalized threshold) and slice `[:RAG_TOP_K]`.

---

## 4. Configuration & Evaluation

### `.env.example`
```env
RAG_RERANK_ENABLED=false
RAG_RERANK_MODEL=BAAI/bge-reranker-base
RAG_RERANK_TOP_N=24
```
*(Note: For ultra-low-RAM machines, `Xenova/ms-marco-MiniLM-L-6-v2` is an even smaller ~80MB alternative supported by `fastembed`.)*

### Benchmarking with Existing Harness
Run your existing evaluation CLI to measure precision lift vs. latency overhead:
```bash
RAG_RERANK_ENABLED=false uv run duckdb-knowledge-base evaluate-multi-hop --corpus docs/evaluations/multi-hop-corpus.json
RAG_RERANK_ENABLED=true  uv run duckdb-knowledge-base evaluate-multi-hop --corpus docs/evaluations/multi-hop-corpus.json
```

---

## 5. Verification Milestones
1. **Milestone 1:** Add `fastembed` dependency, `Dockerfile` warmup layer, and `.env.example` variables.
2. **Milestone 2:** Implement `get_reranker()` and insert reranking stage between RRF fusion and prompt assembly.
3. **Milestone 3:** Run `evaluate-multi-hop` comparison and add unit tests with a mocked `TextCrossEncoder`.
