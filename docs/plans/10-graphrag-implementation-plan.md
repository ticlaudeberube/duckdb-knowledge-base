# GraphRAG Implementation Plan for `duckdb-knowledge-base`

This document outlines an end-to-end engineering plan to add local GraphRAG capabilities directly inside `duckdb-knowledge-base` using DuckDB's `duckpgq` extension, Ollama (`qwen2.5:3b` and `nomic-embed-text`), and the existing hybrid vector/FTS retrieval pipeline.

---

## 1. Architecture & Constraints Alignment

To ensure the solution runs reliably on local CPU hardware without breaking existing workflows:

* **Zero External Services:** All graph nodes, relationships, and provenance links live inside the existing single-file `./data/rag.duckdb` database using relational tables plus DuckDB's `duckpgq` (Property Graph Queries) extension.
* **Strict Feature Gating:** Matching `RAG_REWRITE_ENABLED` and `RAG_MULTI_HOP_ENABLED`, graph indexing and retrieval are gated behind `RAG_GRAPH_ENABLED=false` by default.
* **Small-Model Resilience:** Because `qwen2.5:3b` can produce malformed JSON on open-ended tasks, extraction relies on **constrained entity types**, **Ollama structured JSON outputs**, and **per-chunk error isolation** so a failed chunk never aborts standard ingestion.

---

## 2. Database Schema & Migrations (`src/duckdb_knowledge_base/store.py`)

Extend database initialization and the `rebuild` command with entity-relationship tables, an HNSW vector index for entity lookup, and a `PROPERTY GRAPH` definition.

> **Module note:** there is no `db.py` module. The schema lives in
> `ChunkStore.__init__` in `src/duckdb_knowledge_base/store.py`, and
> `database.py` owns only the connection lifecycle. The `PROPERTY GRAPH` DDL
> must run on the same connection, after `vss` and `fts` are loaded.

### duckpgq Availability (Verified)

`duckpgq` is a **community extension**. It must be installed explicitly, and
the SQL/PGQ grammar must be opted into:

```sql
INSTALL duckpgq FROM community;
LOAD duckpgq;
SET active_grammar_extensions = ['duckpgq'];
```

> **Platform limitation (verified against DuckDB 2.0.1):** `duckpgq` is
> published for `linux_amd64`, `linux_arm64`, `osx_arm64`, and `windows_amd64`,
> but **not** for `osx_amd64` (Intel macOS). `INSTALL duckpgq FROM community`
> returns HTTP 404 on that platform.
>
> This matters for this repository: the README recommends Docker on Intel
> macOS, and the Docker image is `linux_amd64`, so the container path works. A
> direct `uv` install on Intel macOS does **not**. Gate GraphRAG on a successful
> extension load and fail with an actionable message rather than crashing at
> query time.
>
> `duckpgq` also requires opting into the grammar starting with DuckDB v2.0,
> so `SET active_grammar_extensions = ['duckpgq']` is mandatory, not optional.

```sql
-- 2. Entities (Nodes)
CREATE TABLE IF NOT EXISTS kg_entities (
    entity_id VARCHAR PRIMARY KEY,
    canonical_name VARCHAR NOT NULL,
    entity_type VARCHAR NOT NULL, -- PERSON, ORG, SYSTEM, CONCEPT, TOOL, EVENT, OTHER
    description VARCHAR,
    embedding FLOAT[768],         -- Matches EMBEDDING_DIMENSIONS=768
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. Relationships (Edges with Chunk Provenance)
CREATE TABLE IF NOT EXISTS kg_relationships (
    rel_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL REFERENCES kg_entities(entity_id),
    target_id VARCHAR NOT NULL REFERENCES kg_entities(entity_id),
    relation_type VARCHAR NOT NULL, -- Normalized UPPER_SNAKE_CASE (e.g., DEPENDS_ON, AUTHORED_BY)
    evidence_text VARCHAR,
    chunk_id BIGINT NOT NULL,      -- Foreign key to the existing chunks.id column
    weight FLOAT DEFAULT 1.0
);
```

> **`chunk_id` must be `BIGINT`, not `VARCHAR`.** The existing `chunks` table
> declares `id BIGINT PRIMARY KEY DEFAULT nextval('chunks_id_seq')`, and
> `ChunkSearchResult.chunk_id` is an `int`. Using `VARCHAR` would break the
> provenance link and require a lossy conversion.
>
> **The binding must follow the active index unit.** The `BIGINT` type above
> describes the *current* schema, where the indexed unit is a row in `chunks`.
> [Plan 08](./08-parent-child-contextual-chunking-plan.md) replaces those rows
> with `child_chunks`, whose `child_id` is `VARCHAR`, and
> [plan 14](./14-markdown-buffer-profiler-audit-plan.md) keeps the same
> parent/child units. Once plan 08 lands, `kg_relationships.chunk_id` must
> reference `child_chunks.child_id` and therefore be `VARCHAR`. Decide the
> column type in the same milestone that changes the index unit, so the
> provenance link is never split across two schemas.

-- 4. Vector index on entity names + descriptions for fast query-time anchor matching
CREATE INDEX IF NOT EXISTS kg_entities_hnsw_idx
ON kg_entities USING HNSW (embedding) WITH (metric = 'cosine');

-- 5. Property Graph definition over the relational tables
CREATE OR REPLACE PROPERTY GRAPH kb_graph
    VERTEX TABLES (kg_entities)
    EDGE TABLES (
        kg_relationships
            SOURCE KEY (source_id) REFERENCES kg_entities (entity_id)
            DESTINATION KEY (target_id) REFERENCES kg_entities (entity_id)
    );
```

### Docker Build Consideration
Pre-install `duckpgq` in the `Dockerfile` during image build so runtime `docker compose run` commands do not depend on downloading community extensions at startup:

```dockerfile
RUN python -c "import duckdb; duckdb.sql('INSTALL duckpgq FROM community')"
```

---

## 3. Ingestion & Entity Resolution Pipeline (`src/duckdb_knowledge_base/graph_ingest.py`)

When `RAG_GRAPH_ENABLED=true`, run graph extraction immediately after text chunks are embedded and stored during `ingest`.

### Step A: Constrained Extraction via Ollama
Call Ollama's `/api/chat` endpoint with `"format": EXTRACTION_SCHEMA` to enforce valid JSON output:

```python
EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["PERSON", "ORG", "SYSTEM", "CONCEPT", "TOOL", "EVENT", "OTHER"],
                    },
                    "description": {"type": "string"},
                },
                "required": ["name", "type", "description"],
            },
        },
        "relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "relation": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["source", "target", "relation", "evidence"],
            },
        },
    },
    "required": ["entities", "relationships"],
}
```

* **Prompt Guardrail:** Instruct the extraction model to output **at most 5 entities and 5 relationships per 1,000-character chunk** so `OLLAMA_NUM_PREDICT=512` does not truncate JSON mid-response.

### Step B: Two-Stage Entity Resolution (Deduplication)
Prevent duplicate nodes (e.g., `"DuckDB"`, `"DuckDB database"`, `"duckdb"`) before inserting into `kg_entities`:

1. **Exact Lexical Match:** Normalize names via `name.strip().lower()`. If an exact match already exists in `kg_entities`, reuse its `entity_id`.
2. **Semantic Merge:** Embed `f"{name} ({type}): {description}"` using `nomic-embed-text` (preserving Nomic's required task prefix) and compute `array_cosine_similarity` against `kg_entities`:
   * Use `format_embedding_input(text, model, "document")` from
     `src/duckdb_knowledge_base/embeddings.py` rather than hard-coding the
     `search_document: ` prefix, so the prefix stays in one place.
   * If similarity `>= 0.92` (`RAG_GRAPH_SIMILARITY_THRESHOLD`) and `entity_type` matches, merge into the existing `entity_id`.
   * Otherwise, insert a new node into `kg_entities`.

---

## 4. Hybrid Graph + Vector/FTS Retrieval (`src/duckdb_knowledge_base/store.py`)

There is no `retriever.py` module. Hybrid retrieval is
`ChunkStore.search_with_ids()` in `src/duckdb_knowledge_base/store.py`, and
the graph stage must be orchestrated from `RAGPipeline.ask()` in
`src/duckdb_knowledge_base/rag.py` so the graph candidates can be merged with
the vector and BM25 candidates before the prompt is assembled.

When `ask` or `chat` runs with `RAG_GRAPH_ENABLED=true`, execute graph retrieval alongside existing HNSW and BM25 searches.

### Step A: Anchor Node Lookup
1. Embed the user query using Nomic's query prefix. Use `format_embedding_input(query, model, "query")` from `src/duckdb_knowledge_base/embeddings.py`, which applies `search_query: ` for Nomic models.
2. Retrieve the top-`N` (`RAG_GRAPH_ANCHOR_K=5`) seed entities from `kg_entities` with cosine similarity `>= 0.65`.

### Step B: Multi-Hop Subgraph Traversal via SQL/PGQ
Traverse 1-to-2 hop paths starting from anchor `entity_id`s using `GRAPH_TABLE`:

> **`GRAPH_TABLE` requires the grammar opt-in.** Since DuckDB v2.0, every
> connection issuing SQL/PGQ must run
> `SET active_grammar_extensions = ['duckpgq']` after `LOAD duckpgq`,
> otherwise the `GRAPH_TABLE` syntax is not recognised.

```sql
SELECT DISTINCT
    src_name,
    rel_type,
    dst_name,
    evidence_text,
    chunk_id
FROM GRAPH_TABLE (kb_graph
    MATCH (a:kg_entities)-[r:kg_relationships]->{1,2}(b:kg_entities)
    WHERE a.entity_id IN ($anchor_ids)
    COLUMNS (
        a.canonical_name AS src_name,
        r.relation_type AS rel_type,
        b.canonical_name AS dst_name,
        r.evidence_text AS evidence_text,
        r.chunk_id AS chunk_id
    )
)
LIMIT $max_edges;
```

> **Fallback Note:** If variable-length path syntax (`{1,2}`) encounters edge-case issues in a specific DuckDB build, use a standard 2-step `WITH` CTE self-join on `kg_relationships` for identical deterministic results. The CTE fallback also avoids the `duckpgq` platform limitation, so it is the more portable option for direct (non-Docker) installs.

### Step C: Context Assembly & Prompt Budgeting
Respect the repo's context window limits (`OLLAMA_NUM_CTX=4096`, `RAG_PROMPT_CHARS_PER_TOKEN=4`):

1. **Chunk Boosting (RRF):** Pass the distinct `chunk_id`s returned by the graph traversal as a third ranked candidate list into the existing Reciprocal Rank Fusion step alongside HNSW and BM25 candidates.
2. **Structured Graph Facts Block:** Reserve ~20% of the prompt context budget (~2,000 characters) for a compact `Knowledge Graph Relationships` section placed directly above retrieved text passages:

```text
### Knowledge Graph Relationships
- [DuckDB] --(SUPPORTS)--> [HNSW Index]: "DuckDB creates a persistent cosine HNSW index for vector candidates."
- [Docling] --(EXTRACTS)--> [PDF Content]: "Docling extracts PDF and image content in Docker."
```

---

## 5. Configuration, CLI, & Verification Plan

### A. `.env.example` Additions
```env
RAG_GRAPH_ENABLED=false
RAG_GRAPH_MODEL=qwen2.5:3b
RAG_GRAPH_HOPS=2
RAG_GRAPH_ANCHOR_K=5
RAG_GRAPH_MAX_EDGES=15
RAG_GRAPH_SIMILARITY_THRESHOLD=0.92
```

> These must also be added to the `Settings` dataclass and read in
> `Settings.from_env()` in `src/duckdb_knowledge_base/config.py`, following the
> existing `_bool_from_env` / `_positive_int_from_env` helpers. Remember to
> mirror them in `compose.yaml` for both the `rag` and `web` services.

### B. CLI & MCP Additions
* **CLI Inspection Commands:**
  * `uv run duckdb-knowledge-base graph-stats` — prints node count, edge count, and top connected entities.
  * `uv run duckdb-knowledge-base graph-neighbors "<entity>"` — inspects 1-hop neighbors for debugging extraction quality.
* **MCP Tool (`mcp.json`):** Expose `search_knowledge_graph(entity_query: str, hops: int = 1)` returning structured JSON triples and source `chunk_id`s.

> The `graph-stats` and `graph-neighbors` subcommands do not exist yet. Register
> them in `build_parser()` in `src/duckdb_knowledge_base/cli.py`. The MCP tool
> belongs to the server built in plan 09, not to the current
> `mcp-server-motherduck` configuration.

### C. Verification & Benchmarking Sequence
1. **Unit Tests (`tests/test_graph.py`):** Mock Ollama structured JSON responses to verify entity deduplication, `chunk_id` foreign-key provenance, and `rebuild --yes` cleanup.
2. **Integration Smoke Test:** Ingest cross-referencing Markdown/PDF files with `RAG_GRAPH_ENABLED=true` and run `graph-stats` to confirm edges connect entities across documents.
3. **Multi-Hop Benchmark:** Run `evaluate-multi-hop --corpus docs/evaluations/multi-hop-corpus.json` across three configurations to compare ingestion time, query latency, and answer accuracy:
   * Baseline Hybrid (`RAG_MULTI_HOP_ENABLED=false, RAG_GRAPH_ENABLED=false`)
   * Iterative Multi-Hop (`RAG_MULTI_HOP_ENABLED=true, RAG_GRAPH_ENABLED=false`)
   * GraphRAG (`RAG_MULTI_HOP_ENABLED=false, RAG_GRAPH_ENABLED=true`)

---

## 6. Recommended Implementation Milestones

1. **Milestone 1:** Add `kg_entities` and `kg_relationships` DDL, `duckpgq` initialization (including `SET active_grammar_extensions`), `Dockerfile` pre-install, and `graph-stats` CLI command.
2. **Milestone 2:** Implement `graph_ingest.py` with Ollama structured JSON extraction and two-stage entity resolution.
3. **Milestone 3:** Integrate subgraph traversal, RRF chunk boosting, and `Knowledge Graph Relationships` prompt formatting into `store.py` and `rag.py`.
4. **Milestone 4:** Add Streamlit sidebar toggle, MCP tool endpoint, unit tests, and run `evaluate-multi-hop` benchmarks.

> **Prerequisites:** this plan depends on the evaluated RRF retrieval path
> (efficiency plan, Phase 3) for the chunk-boosting merge, and it needs a
> working `duckpgq` install. On Intel macOS a direct `uv` install cannot load
> `duckpgq`; use the Docker path or the CTE traversal fallback.
>
> **Interaction with [plan 15](./15-metadata-contextual-quality-gate-plan.md).**
> Graph candidates must pass the same source eligibility filter as the vector
> and BM25 candidates before they are merged into the candidate list. A
> quarantined document must not re-enter retrieval through the graph path.
