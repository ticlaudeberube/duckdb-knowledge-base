# Multi-Turn Chat and Multi-Hop RAG Plan

## Problem

The current application renders chat messages in Streamlit session state, but
`ask()` is stateless: Ollama receives only the latest question and passages
retrieved for that question. The system has one embedding call and one hybrid
retrieval pass, so standalone follow-ups and evidence that requires multiple
retrieval steps are not reliably supported.

The implementation should introduce two bounded capabilities:

1. **Multi-turn chat sessions:** maintain conversation context and answer
   follow-up questions coherently.
2. **Constrained multi-hop retrieval:** use follow-up query rewriting and at
   most one or two additional retrieval passes to gather missing evidence.

## Recommended Scope

Start with persistent local chat sessions and a conservative fixed-depth
retrieval loop. Do not begin with autonomous agent tooling or an unbounded
search loop.

Recommended defaults:

- session stored in the existing DuckDB database;
- conversation window limited to recent turns;
- one follow-up query rewrite per user turn;
- maximum of two retrieval rounds per answer;
- retrieve 3 to 6 passages per round, with final context de-duplicated;
- no streaming initially, to keep implementation and cancellation behavior
  straightforward;
- CLI support for `chat` and optional session selection;
- clear source attribution for every answer.

## Feasibility with the Current App

The change is feasible without replacing DuckDB or adding an application
server:

- Ollama's Python client already supports ordered `messages` with `role`,
  `content`, and tool-neutral chat calls.
- DuckDB already serves as the local persistent database and can store chat
  sessions and messages.
- The existing hybrid `ChunkStore.search()` can be reused for each retrieval
  round.
- Streamlit already has a chat UI and session-state support.
- The Docker model configuration is host-proxied and requires no Compose
  topology change.

The main feasibility concerns are resource and context limits:

- the default chat model is `qwen2.5:3b`;
- `OLLAMA_NUM_CTX` defaults to 4096 tokens;
- `OLLAMA_NUM_PREDICT` defaults to 512 tokens;
- multiple retrieval rounds increase embedding calls and latency;
- including full conversation history may crowd out retrieved source passages;
- local CPU inference can make query rewriting and answer generation slow;
- concurrent DuckDB writers should remain out of scope.

Do not send the entire chat transcript plus every retrieved passage into the
default 4K context. Preserve a small recent-turn window, rewrite follow-ups
into standalone queries, and cap final context by token/character budget.

## Architecture Changes

### 1. Add chat persistence

Create DuckDB tables for sessions and messages:

- `chat_sessions`: stable ID, title, timestamps, optional model identifiers;
- `chat_messages`: session ID, role, content, source list or source snapshot,
  turn index, timestamps.

Add store operations to:

- create a session;
- list sessions;
- load a bounded message window;
- append a message;
- update or delete a session;
- optionally purge old sessions.

Keep the existing chunk table and vector index unchanged. Add only the chat
tables to `ChunkStore`.

### 2. Define a conversation-aware RAG API

Change `ask()` to accept a bounded history of chat messages and retrieve against
a rewritten standalone question.

Recommended result types:

- `Answer.text`;
- `Answer.sources`;
- `Answer.retrieved_queries`;
- `Answer.context_passages`, or passage identifiers for diagnostics.

Preserve a `top_k` control but add separate limits for:

- passages per retrieval round;
- maximum retrieval rounds;
- conversation-turn budget;
- Ollama output budget.

The CLI and Streamlit can keep using the same RAG API without duplicating
retrieval logic.

### 3. Implement follow-up query rewriting

Before search, send a constrained prompt to Ollama that asks for one standalone
search query based on:

- the recent conversation;
- the latest user question;
- no answer-generation instructions.

For example, "Who founded that company?" becomes a query such as "Who founded
the company discussed in the prior turn?"

Fallback behavior:

- if rewriting fails, embed and search the original question;
- if rewriting returns an empty or oversized query, reject it and use the
  original question;
- never let the rewrite model return arbitrary instructions or tool calls.

For the CPU-friendly default model, query rewriting may add noticeable latency.
It should use a small response limit and must not use the answer-generation
system prompt.

### 4. Implement bounded multi-hop retrieval

Use a fixed-depth loop with a maximum of two rounds:

Round 1:

1. rewrite or normalize the follow-up question;
2. embed the standalone query;
3. run hybrid vector/BM25 retrieval;
4. store unique passages and sources.

Round 2, only when needed:

1. ask the chat model or a structured follow-up prompt to identify one missing
   entity or fact;
2. embed a generated follow-up query;
3. retrieve additional passages;
4. merge passages with round-one evidence, deduplicating by chunk ID.

Stop when:

- the round limit is reached;
- no new passage is found;
- the follow-up query fails or duplicates the previous query;
- the context budget would be exceeded.

Avoid asking the model to autonomously choose tools or issue arbitrary repeated
queries in this version.

### 5. Build the final answer prompt

Construct a compact prompt containing:

- a grounded-answer system instruction;
- a recent bounded conversation summary or recent message window;
- deduplicated, ranked source passages;
- the latest user question.

Keep source paths and passage text visible to the UI. Retain unique sources in
the answer result. Treat the chat transcript as context, not as evidence:
claims must still be grounded in retrieved passages.

### 6. Update the Streamlit UI

Add session controls beside or above the chat:

- new chat;
- select existing chat;
- rename or delete chat;
- clear active chat;
- show retrieved queries and source expander for diagnostics.

Replace the bare `"messages"` session-state list with active session ID plus
persisted message loading. Streamlit reruns may keep a cached session ID, but
message content should come from DuckDB rather than solely from transient state.

Continue using the existing chat components and design style.

### 7. Add CLI chat support

Add commands such as:

```text
duckdb-knowledge-base chat
duckdb-knowledge-base chat --session <id>
duckdb-knowledge-base chat --new
```

Use the same session store and RAG API as Streamlit. Keep `ask` unchanged for
backward compatibility, but route it through a stateless wrapper.

## Ollama Configuration Recommendations

The current configuration is sufficient for a phased implementation:

- no Ollama Compose service changes are needed;
- `nomic-embed-text` should remain the embedding model;
- `qwen2.5:3b` can perform query rewriting and final answers, but rewriting
  should use a shorter output limit;
- `OLLAMA_NUM_CTX=4096` should remain the default initially;
- `OLLAMA_NUM_PREDICT=512` is adequate for answers but may need a lower rewrite
  limit;
- the host Ollama service should expose models to Docker through
  `host.docker.internal`.

Add settings rather than hard-code resource policies:

- `RAG_HISTORY_TURNS` for bounded conversation history;
- `RAG_MAX_HOPS` for maximum retrieval rounds;
- `RAG_REWRITE_MAX_TOKENS` for rewrite responses;
- `RAG_CONTEXT_CHAR_LIMIT` or token estimate for merged evidence.

If the chat model is changed to a larger model, update context assumptions and
latency expectations in configuration documentation. If the embedding model or
dimensions change, rebuild the existing vector data.

## Testing Plan

Add focused unit tests for:

- session creation and message persistence;
- bounded history loading;
- standalone follow-up query rewriting;
- rewrite failure fallback to the original question;
- duplicate follow-up query cancellation;
- de-duplicated passages and sources across two rounds;
- a two-hop retrieval scenario;
- context-budget truncation;
- a history window that fits configuration limits;
- CLI session selection;
- Streamlit active-session state and history rendering.

Use Ollama mocks for deterministic tests of query rewriting and answer
generation. Keep at least one integration test with a real Ollama instance
for retrieval correctness and model behavior.

## Rollout Sequence

1. Add chat-session persistence and store operations.
2. Introduce a conversation-history-aware RAG API with no extra retrieval hop.
3. Add follow-up query rewriting and session-aware Streamlit/CLI chat.
4. Add one bounded second retrieval pass.
5. Add diagnostics for rewritten queries and source passages.
6. Evaluate answer quality and latency with representative follow-up questions.

This sequence delivers usable multi-turn chat before the more complex multi-hop
retrieval behavior.

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| 4K context becomes crowded | Bound history, passages, and context characters |
| Rewrite model adds latency | Use short rewrite prompts and low output limits |
| Rewrite changes meaning | Show rewritten query; fall back to original on failure |
| Multi-hop loop fails to stop | Fixed round and query duplication limits |
| Concurrent DuckDB writes | Preserve one-writer operation and document sequential use |
| Chat history leaks prior claims | Label history as conversational context, sources as evidence |
| Large sessions grow the database | Paginate history and optional archival/purge |
| CPU inference is slow | Retrieval in parallel with UI progress; keep 3B answer model |

## Deliverables

- chat session and message persistence;
- session-aware RAG API;
- bounded follow-up query rewriting;
- one- or two-hop retrieval;
- Streamlit session management;
- CLI chat commands;
- Ollama configuration additions;
- architecture and README documentation updates;
- focused unit and integration tests.
