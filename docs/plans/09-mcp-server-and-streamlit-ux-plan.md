# Implementation Plan: Expanded MCP Server & Streamlit Citation UX

**Target Repository:** `duckdb-knowledge-base`  
**Goal:** Turn `duckdb-knowledge-base` into a full local knowledge tool for AI coding agents (Claude Desktop, Cursor, VS Code) via MCP, and add interactive source inspection drawers in Streamlit.

---

## 1. Expanded MCP Server (`src/duckdb_knowledge_base/mcp_server.py`)

### Existing MCP Configuration
The repository already contains `mcp.json` and `.vscode/mcp.json`. Both point
at the third-party `mcp-server-motherduck` package, not at this project:

```json
{
  "mcpServers": {
    "duckdb-knowledge-base": {
      "type": "stdio",
      "command": "uvx",
      "args": ["mcp-server-motherduck", "--db-path", "${workspaceFolder}/data/rag.duckdb"]
    }
  }
}
```

That server exposes generic DuckDB table access over `rag.duckdb`. It does not
expose the project's retrieval pipeline, and it can mutate the database
directly, bypassing the retrieval and provenance rules the app enforces.
Replacing it with a purpose-built server is the goal of this plan.

### Server Framework
Use the official MCP Python SDK, `mcp` (add `mcp>=1.0` to `pyproject.toml`).

> **Important:** the SDK v2 renamed `FastMCP` to `MCPServer`. Use:
> ```python
> from mcp.server.mcpserver import MCPServer
>
> mcp = MCPServer("duckdb-knowledge-base")
> ```
> The v1 import `from mcp.server.fastmcp import FastMCP` still appears in older
> examples but is the pre-v2 API. In v2 the default server name is
> `mcp-server`, so pass an explicit name if you want it to stay
> `duckdb-knowledge-base`.

Expose five focused, read/write tools backed by the existing pipeline:
1. **`search_knowledge_base(query: str, top_k: int = 6, source_filter: str | None = None)`**
   * Runs your hybrid HNSW + BM25 (+ optional reranker/graph) pipeline and returns structured JSON passages with `chunk_id`, `source_path`, `score`, and `text`.
   * Note: `page_number` and `section_title` are **not** currently available. The `chunks` table stores only `id`, `source`, `content`, and `embedding`, and `ChunkSearchResult` exposes only `chunk_id`, `source`, `content`, and `score`. Adding page or section metadata requires a schema change (see plan 08) before these tools can return it.
   * [Plan 15](./15-metadata-contextual-quality-gate-plan.md) adds a metadata
     filter to the retrieval call. When it lands, this tool must accept the
     same `RetrievalFilter` so an agent can restrict its search to eligible
     documents. The filter is optional and defaults to no filter.
2. **`ask_knowledge_base(question: str, top_k: int = 6)`**
   * Executes full RAG synthesis via Ollama and returns the grounded answer alongside structured citations.
3. **`list_documents()`**
   * Queries indexed files, chunk counts, ingestion timestamps, and total DB stats so agents know what knowledge is available before searching.
   * Note: `ChunkStore.stats()` already returns `(chunk_count, source_count)`.
     `indexed_documents` exists, but per-file rows are not yet a trustworthy
     lifecycle ledger until plan 05's atomic update and deletion reconciliation
     land.
4. **`get_document_chunks(source_path: str, start_index: int = 0, limit: int = 10)`**
   * Allows an MCP client to read sequential chunks of a specific file when a search hit needs broader reading.
   * Note: the `chunks` table has no per-chunk ordinal column, so "sequential chunks" must be ordered by `id`.
5. **`ingest_note(title: str, content: str, tags: list[str] = [])`**
   * Saves a Markdown note into `data/ingestion/notes/<slug>.md` and immediately indexes it into `rag.duckdb`, letting AI agents persist discoveries into your knowledge base.
   * Note: `ingest_folder()` indexes a whole folder, not a single file. Either add a single-source ingest path or write the note and re-run the folder ingest.

### Updated `mcp.json` Template
```json
{
  "mcpServers": {
    "duckdb-knowledge-base": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "duckdb-knowledge-base", "mcp"],
      "env": {
        "RAG_DB_PATH": "./data/rag.duckdb"
      }
    }
  }
}
```

> The `mcp` subcommand does not exist yet. Register it in `build_parser()` in
> `src/duckdb_knowledge_base/cli.py`.

---

## 2. Streamlit Interactive Citations & Inspector (`src/duckdb_knowledge_base/app.py`)

### Feature A: Structured Citation Metadata in Chat History
Store retrieved source metadata (`chunk_id`, `source_path`, `snippet`) in the DuckDB chat session table alongside assistant messages so citations persist across page reloads.

> **What exists today:** `chat_messages.source_snapshot` is already a `VARCHAR`
> column holding a JSON-serialized list of source **paths** only, written by
> `ConversationStore.append_message()` from `answer.sources`. It does not store
> chunk IDs, scores, or snippets.
>
> `Answer` already carries `chunk_ids`, so the data is available at write time;
> it just is not persisted. Two options:
> * Extend `source_snapshot` to hold a richer JSON object (no schema change,
>   but the column semantics change).
> * Add a separate `citation_snapshot` column (cleaner, needs a migration and
>   a fallback for existing rows).
>
> `page_number`, `section_title`, `vector_score`, and `bm25_score` are **not**
> available today and depend on the schema work in plan 08 and the RRF work in
> the efficiency plan. `ChunkSearchResult` currently exposes a single
> combined `score`.

### Feature B: Expandable Source Cards Under Each Answer
Render a clean `"Sources (N)"` expander beneath each assistant turn in `app.py`:
* Display clickable pills/sub-expanders for each cited passage: e.g., **`architecture.md` (RRF: 0.032)**.
* Inside each source card, show:
  * Exact retrieved text passage.
  * Retrieval breakdown badges (`Vector Rank #1`, `BM25 Rank #3`, `Graph Hop #1`).
  * A `"View surrounding context"` button that fetches the neighbouring chunks from DuckDB.
  * Note: there is no `chunk_index` column. Neighbour lookup must use `id` ordering within the same `source`, or a new ordinal column.

### Feature C: Corpus & Health Sidebar Panel
Add a compact `"Knowledge Base Status"` card in the Streamlit sidebar displaying:
* Indexed document count & total chunks.
* Active pipeline toggles (`Hybrid Search`, `Query Rewrite`, `Multi-Hop`, `Reranker`, `Knowledge Graph`).
* One-click `"Clear Semantic Cache"` button.

> The sidebar already shows document and passage counts via `_read_stats()`,
> which calls `ChunkStore.stats()`. The pipeline toggles for `Reranker` and
> `Knowledge Graph` depend on settings that do not exist yet (plans 07 and 06).

> **Interaction with
> [plan 14](./14-markdown-buffer-profiler-audit-plan.md).** Plan 14 adds an
> `Audit & Quality` tab whose read-only queries live in
> `src/duckdb_knowledge_base/audit.py`. The MCP tools in this plan should call
> those same helpers rather than re-implementing the SQL, and the tab and the
> MCP server must share one read-only database entry point, because
> `ChunkStore.__init__` creates tables and indexes and so cannot serve a
> read-only check.

---

## 3. Verification Milestones
1. **Milestone 1:** Implement the 5 MCP tools with the `mcp` SDK (`MCPServer`) and verify using `mcp dev` / MCP Inspector.
2. **Milestone 2:** Persist citation metadata per assistant turn in the DuckDB session history.
3. **Milestone 3:** Render interactive source drawers and sidebar pipeline status in `src/duckdb_knowledge_base/app.py`.
