# Implementation Plan: Expanded MCP Server & Streamlit Citation UX

**Target Repository:** `duckdb-knowledge-base`  
**Goal:** Turn `duckdb-knowledge-base` into a full local knowledge tool for AI coding agents (Claude Desktop, Cursor, VS Code) via MCP, and add interactive source inspection drawers in Streamlit.

---

## 1. Expanded MCP Server (`src/duckdb_knowledge_base/mcp_server.py`)

Your repo already includes `mcp.json`. Expand the MCP server (using `mcp` / `FastMCP`) to expose five focused, read/write tools backed directly by `rag.duckdb`:

### Tool Specifications
1. **`search_knowledge_base(query: str, top_k: int = 6, source_filter: str | None = None)`**
   * Runs your hybrid HNSW + BM25 (+ optional reranker/graph) pipeline and returns structured JSON passages with `chunk_id`, `source_path`, `page_number`, `score`, and `text`.
2. **`ask_knowledge_base(question: str, top_k: int = 6)`**
   * Executes full RAG synthesis via Ollama and returns the grounded answer alongside structured citations.
3. **`list_documents()`**
   * Queries indexed files, chunk counts, ingestion timestamps, and total DB stats so agents know what knowledge is available before searching.
4. **`get_document_chunks(source_path: str, start_index: int = 0, limit: int = 10)`**
   * Allows an MCP client to read sequential chunks of a specific file when a search hit needs broader reading.
5. **`ingest_note(title: str, content: str, tags: list[str] = [])`**
   * Saves a Markdown note into `data/ingestion/notes/<slug>.md` and immediately indexes it into `rag.duckdb`, letting AI agents persist discoveries into your knowledge base.

### Updated `mcp.json` Template
```json
{
  "mcpServers": {
    "duckdb-knowledge-base": {
      "command": "uv",
      "args": ["run", "duckdb-knowledge-base", "mcp"],
      "env": {
        "RAG_DB_PATH": "./data/rag.duckdb"
      }
    }
  }
}
```

---

## 2. Streamlit Interactive Citations & Inspector (`src/duckdb_knowledge_base/app.py`)

### Feature A: Structured Citation Metadata in Chat History
Store retrieved source metadata (`chunk_id`, `source_path`, `page_number`, `section_title`, `vector_score`, `bm25_score`, `snippet`) in your DuckDB chat session table alongside assistant messages so citations persist across page reloads.

### Feature B: Expandable Source Cards Under Each Answer
Render a clean `"Sources (N)"` expander beneath each assistant turn in `app.py`:
* Display clickable pills/sub-expanders for each cited passage: e.g., **`architecture.md` (Section: Hybrid Retrieval | RRF: 0.032)**.
* Inside each source card, show:
  * Exact retrieved text passage.
  * Retrieval breakdown badges (`Vector Rank #1`, `BM25 Rank #3`, `Graph Hop #1`).
  * A `"View surrounding context"` button that fetches `chunk_index - 1` and `chunk_index + 1` from DuckDB.

### Feature C: Corpus & Health Sidebar Panel
Add a compact `"Knowledge Base Status"` card in the Streamlit sidebar displaying:
* Indexed document count & total chunks.
* Active pipeline toggles (`Hybrid Search`, `Query Rewrite`, `Multi-Hop`, `Reranker`, `Knowledge Graph`).
* One-click `"Clear Semantic Cache"` button.

---

## 3. Verification Milestones
1. **Milestone 1:** Implement the 5 MCP tools with `FastMCP` and verify using `mcp dev` / MCP Inspector.
2. **Milestone 2:** Persist `sources_json` per assistant turn in DuckDB session history.
3. **Milestone 3:** Render interactive source drawers and sidebar pipeline status in `src/duckdb_knowledge_base/app.py`.
