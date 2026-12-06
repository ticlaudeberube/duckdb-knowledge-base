# Multi-Turn Chat and Multi-Hop RAG Plan

## Goal

Add usable multi-turn chat to the existing DuckDB Knowledge Base without
turning the application into an autonomous agent or overflowing the default
4096-token Ollama context.

The implementation has three bounded capabilities:

1. maintain recent conversation context in DuckDB;
2. optionally contextualize a chat follow-up before its initial retrieval; and
3. optionally perform one additional retrieval pass for a clearly identified
   evidence gap.

The MVP does not include an arbitrary retrieval loop, tool calling,
streaming, summarization, or concurrent DuckDB writers.

## Current baseline

- `ChunkStore` provides persistent chunks and hybrid vector/BM25 search.
- `ask()` performs one embedding and one retrieval pass by default and remains
  stateless.
- Streamlit loads active-session transcripts from `ConversationStore`; Ollama
  retrieval remains single-hop by default.
- Ollama is external to Docker and is reached through `OLLAMA_HOST_DOCKER`.
- Default inference uses a 4096-token context and 512 output tokens.
- The CLI and web app use the same Python package and DuckDB file.

The first deliverable proves conversation-aware, single-hop chat. A feature-gated
evidence-gap second-hop foundation is implemented and disabled until evaluation
shows that it improves answers enough to justify its latency. Conversation-aware
query rewriting is also implemented as a separate opt-in stage and remains
disabled by default.

## MVP success criteria

- A chat session survives Streamlit reruns and CLI process restarts.
- Every answer receives a bounded recent transcript.
- Retrieved passages are the only evidence used for factual claims.
- `ask()` remains stateless and backward compatible.
- Retrieved evidence is reduced to an estimated prompt budget while preserving
  the question and bounded recent history.
- No unbounded or repeated retrieval loop is possible.
- Ollama calls are mocked in deterministic unit tests.

## Lean rollout

### Phase 1: persist chat sessions (implemented)

Add a separate `ConversationStore` instead of extending `ChunkStore` with chat
responsibilities.

Store only:

- session ID, title, and timestamps;
- message ID, session ID, role, turn index, content, timestamps;
- source snapshot identifiers for assistant messages.

Initial operations:

- create or select a session;
- load a bounded recent window;
- append a message.

Defer rename, delete, purge, archival, and pagination until real usage requires
them.

### Phase 2: conversation-aware RAG (implemented)

Introduce these narrow components:

```text
ConversationStore
  |
ChatService -> RAGPipeline
                 |
                 +-> EvidenceRetriever
                 +-> ContextBuilder
                 +-> AnswerGenerator
```

Responsibilities:

- `ConversationStore`: session persistence only.
- `ChatService`: turn sequencing and session coordination.
- `EvidenceRetriever`: embedding and hybrid retrieval.
- `ContextBuilder`: history and passage budgeting.
- `AnswerGenerator`: Ollama answer generation.
- `RAGPipeline`: coordinates the stages above.

Recommended API shape:

```python
def ask(question, settings, store, top_k=6) -> Answer:
    """Stateless compatibility wrapper."""


def ask_chat(
    session_id,
    question,
    settings,
    conversation_store,
    chunk_store,
    top_k=6,
) -> Answer:
    """Conversation-aware chat entry point."""
```

Do not make `ask()` load state implicitly. Streamlit and CLI should construct
the same `ChatService` and `RAGPipeline`.

### Phase 3: opt-in chat query contextualization (implemented)

The rewrite stage runs only for chat turns with history and before initial
retrieval. It is controlled by `RAG_REWRITE_ENABLED` and remains disabled by
default. The rewrite input contains:

- the latest question;
- at most two to four recent complete turn pairs;
- no source passages.

Use a fixed JSON response:

```json
{
  "standalone_query": "Who founded the company discussed in the prior turn?"
}
```

Use a rewrite-specific prompt, bounded `num_predict`, and a maximum query
length.

Fallback behavior:

- Ollama failure: use the original question;
- empty or malformed output: use the original question;
- oversized output: use the original question;
- normalized duplicate: use the original question.

A rewrite must never be sent to the answer model as an instruction.
The answer model still receives the original user question, history, and
retrieved passages. Stateless `ask()` remains unchanged.

### Phase 4: feature-gated second hop (implemented; measurement ongoing)

The feature-gated second-hop foundation is implemented independently of query
rewriting. It is disabled by default and can be enabled only for measurement:

- `RAG_MULTI_HOP_ENABLED=false` by default;
- `RAG_MAX_HOPS=1` by default;
- `RAG_MAX_HOPS=2` enables one follow-up round;
- `RAG_FOLLOW_UP_MAX_CHARS=256` bounds follow-up query length.

Evaluate query rewriting separately with `evaluate-chat`; it compares
conversation-aware single-hop retrieval against single-hop retrieval using the
raw latest question. `evaluate-multi-hop` compares one-hop with two-hop while
keeping rewriting disabled, so the two effects are not conflated.

If evidence-gap evaluation is positive, require structured output:

```json
{
  "needs_second_hop": true,
  "follow_up_query": "population of the company founded by Ada",
  "reason": "The first retrieval identifies Ada's company but not population"
}
```

The model may propose one follow-up query. Application code decides whether to
execute it.

Stop retrieval when:

- the maximum of two rounds is reached;
- no evidence-gap request is produced;
- the follow-up is empty or oversized;
- the follow-up duplicates an earlier query;
- retrieval returns no unseen chunk IDs;
- merged evidence would exceed the context budget;
- structured output is malformed.

No tool names or arbitrary commands are accepted from the model.

## Persistence schema

Use the existing DuckDB file, but keep chat persistence in a dedicated store
class:

```sql
CREATE TABLE IF NOT EXISTS chat_sessions (
    id VARCHAR PRIMARY KEY,
    title VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id VARCHAR PRIMARY KEY,
    session_id VARCHAR NOT NULL,
    turn_index BIGINT NOT NULL,
    role VARCHAR NOT NULL,
    content VARCHAR NOT NULL,
    source_snapshot VARCHAR,
    created_at TIMESTAMP NOT NULL,
    UNIQUE (session_id, turn_index, role)
);
```

The store creates these tables if absent. The schema does not declare a
database-level foreign key from messages to sessions.

Session deletion and rename remain deferred.

## Retrieval and provenance

Extend hybrid search results with chunk identity:

```text
chunk_id
source
content
vector_score
keyword_score
combined_score
```

The implementation omits second-hop results whose chunk IDs already appeared
in the initial results. It retains initial result order and appends unseen
follow-up results; it does not globally rerank the merged list.

The `Answer` result exposes:

- answer text;
- unique source paths and chunk IDs for the retrieved results;
- `rewritten_query` when the initial retrieval query differs from the original;
- `follow_up_query` when a second-hop retrieval was accepted; and
- the assembled context character count before prompt-level truncation.

The original question remains the caller's input and is sent to answer
generation; it is not duplicated as a field on `Answer`.

Source attribution should include chunk provenance, not only a filename.

## Context budgeting

The 4K context is shared by system instructions, history, evidence, question,
and output.

Use a conservative token estimate and reserve output tokens. The current prompt builder preserves the fixed instructions, question, and
history, then reduces retrieved evidence to the estimated remaining budget.
History is bounded by turn-pair count, not character count; very long messages
can exceed the model's actual context window. Context inclusion priority is:

1. system instructions, current question, and bounded recent conversation;
2. highest-ranked retrieved passages within the estimated remaining budget;
3. diagnostics stay outside the answer prompt.

Initial defaults:

- history: 2 to 4 complete turn pairs;
- passages per round: 3 to 6;
- maximum retrieval rounds: 1 initially;
- answer output: existing `OLLAMA_NUM_PREDICT=512`;
- rewrite output: at most 128 tokens.

The transcript is conversational context, not evidence. Final prompts must tell
the model to ground factual claims in retrieved passages and say when the
passages do not contain an answer.

## Streamlit changes

MVP:

- show active session history;
- add “New chat”;
- load messages from DuckDB after reruns;
- append messages through `ChatService`;
- keep source display in expandable sections.

Defer:

- session list and selection;
- rename/delete;
- rewritten-query diagnostics;
- streaming and cancellation.

## CLI changes

MVP commands:

```text
duckdb-knowledge-base chat
duckdb-knowledge-base chat --session <id>
duckdb-knowledge-base chat --new
```

Keep `ask` unchanged and stateless.

Evaluation commands:

```text
duckdb-knowledge-base evaluate-chat
duckdb-knowledge-base evaluate-multi-hop
```

`evaluate-chat` isolates initial-query contextualization. `evaluate-multi-hop`
isolates the second-hop effect with query rewriting disabled.

## Configuration

Add only configuration justified by implementation phases:

| Environment variable | Suggested default | Purpose |
|---|---|---|
| `RAG_HISTORY_TURNS` | `4` | Complete conversation turn pairs |
| `RAG_REWRITE_ENABLED` | `false` | Opt-in chat query contextualization |
| `RAG_REWRITE_MAX_CHARS` | `256` | Maximum accepted standalone-query length |
| `RAG_REWRITE_MAX_TOKENS` | `128` | Rewrite response budget |
| `RAG_MULTI_HOP_ENABLED` | `false` | Opt-in evidence-gap second hop |
| `RAG_MAX_HOPS` | `1` | Maximum retrieval rounds |
| `RAG_FOLLOW_UP_MAX_CHARS` | `256` | Maximum second-hop query length |

Existing embedding and DuckDB settings remain unchanged.

## SOLID boundaries

- **SRP:** separate persistence, chat orchestration, retrieval, prompting, and
  answer generation. Do not place chat persistence in `ChunkStore`.
- **OCP:** feature-controlled retrieval stages should not require rewriting
  `ChatService`.
- **LSP:** use protocols; do not add inheritance solely for Ollama mocks or
  future providers.
- **ISP:** use narrow interfaces for embedding, rewriting, retrieval, and answer
  generation.
- **DIP:** `ChatService` depends on abstractions and receives concrete stores
  and pipeline implementations through dependency injection.

Avoid abstractions that exist only for hypothetical future implementations.

## Testing plan

Unit tests:

- session creation and bounded history loading;
- append ordering and role validation;
- stateless `ask()` behavior;
- rewrite success, failure, and malformed output;
- duplicate rewrite cancellation;
- chunk-ID de-duplication across rounds;
- context-budget truncation;
- source snapshot persistence;
- CLI session selection;
- Streamlit active-session state;
- no second retrieval call in one-hop mode.

Integration tests:

- real DuckDB persistence;
- real Ollama rewrites and answer generation;
- real hybrid retrieval for a curated follow-up dataset;
- no context overflow under configured limits.

Use Ollama mocks for deterministic tests and retain at least one real-Ollama
suite.

## Evaluation and go/no-go gates

Automate corpus execution with:

```bash
uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json
```

Use `evaluate-chat` to compare raw and history-contextualized initial queries;
it disables second-hop retrieval to isolate rewriting. Use
`evaluate-multi-hop` to compare one-hop and two-hop with rewriting disabled.
Both report summary metrics and per-case answers, retrieved sources, queries,
latency deltas, and timing. Expected answer-term matching is a lexical smoke
check, not an unsupported-claim judge; inspect the emitted answers against
their source passages. Unit tests cover malformed, duplicate, no-unseen-chunk,
one-round, and context-budget stop behavior.

### Initial local evaluation (2026-12-05)

The five-case starter corpus was run against the local DuckDB index and Ollama.
The evaluation commands kept the two optional stages isolated:

| Comparison | Baseline | Optional stage | Latency |
|---|---:|---:|---:|
| `evaluate-chat`: Recall@K | 1.00 | 1.00 | — |
| `evaluate-chat`: MRR | 0.633 | 1.00 | — |
| `evaluate-chat`: expected answer-term rate | 0.50 | 0.75 | — |
| `evaluate-chat`: average latency | 24.19 s | 33.90 s | +9.71 s (+40.1%) |
| `evaluate-multi-hop`: Recall@K | 1.00 | 1.00 | — |
| `evaluate-multi-hop`: MRR | 0.633 | 0.633 | — |
| `evaluate-multi-hop`: expected answer-term rate | 0.25 | 0.25 | — |
| `evaluate-multi-hop`: average latency | 26.69 s | 72.67 s | +45.98 s (+172.3%) |

Query contextualization rewrote 3 of 5 cases. The configured two-hop run
executed **zero follow-up retrievals**, so it measured evidence-gap detection
overhead but did not demonstrate second-hop retrieval benefit. The index also
contains multiple copies/paths for some expected sources. These results are a
small, noisy smoke-test sample: lexical answer-term matching is not a
correctness judge, and source metrics may be affected by duplicate documents.
They do not justify enabling either stage by default. Keep both disabled while
expanding the corpus and manually reviewing answer grounding.

The starter local evaluation corpus covers standalone, pronoun-resolution,
cross-source, and unanswerable cases. Expand and maintain the corpus to cover:

- entity carry-forward;
- two-hop questions;
- contradictory passages;
- multiple source documents.

Record correctness, unsupported claims, source relevance, missing evidence,
retrieval rounds, latency, context estimate, and duplicate query count.

| Measure | Gate |
|---|---|
| Unsupported claim regression | No increase |
| Context overflow | 0 |
| Duplicate second-hop executions | 0 |
| Contextualized retrieval quality | Demonstrated before enabling rewrite |

Keep rewriting and the second-hop feature disabled until measurements justify
the extra calls. Both features are measurement foundations, not enabled global
behavior.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| 4K context overflow | Hard token budget and reserved output |
| Rewrite changes meaning | Feature flag and original-question fallback |
| Prior claims treated as evidence | Label history as context only |
| Extra model calls increase latency | Defer rewrite and second hop |
| Database grows | Bound returned history |
| Concurrent writers | Preserve sequential use |
| HNSW persistence instability | Preserve existing index lifecycle |
| Interfaces diverge | Share `ChatService` and persisted state |

## Deliverables

- chat session tables and store;
- conversation-aware RAG API;
- query contextualization is implemented but opt-in and disabled by default;
- bounded second-hop foundation is implemented but disabled by default;
- follow-up retrieval requires evidence-gap evaluation and go/no-go measurement.
- chunk-level provenance;
- CLI and Streamlit MVP;
- tests and evaluation results;
- README and architecture updates.
