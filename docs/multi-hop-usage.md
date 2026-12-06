# Multi-Hop Retrieval Usage

This guide covers two independent, optional chat retrieval stages:
conversation-aware query rewriting before the first retrieval, and one
evidence-gap follow-up retrieval after it. Both are disabled by default.

## Current behavior

The application has two retrieval modes:

1. **Single-hop:** one embedding, one hybrid retrieval pass, one answer.
2. **Feature-gated two-hop:** one initial retrieval pass, an evidence-gap
   decision, and at most one follow-up retrieval pass.

For persisted chat, an additional opt-in stage can contextualize the latest
question before the first retrieval. It uses recent chat history to resolve
references such as "it" or "that company"; it does not answer the question.

The default is single-hop:

```env
RAG_REWRITE_ENABLED=false
RAG_MULTI_HOP_ENABLED=false
RAG_MAX_HOPS=1
RAG_REWRITE_MAX_CHARS=256
RAG_REWRITE_MAX_TOKENS=128
```

Do not set `RAG_MAX_HOPS` to more than `2`. The implementation permits only
`1` or `2`; a value of `10` is invalid and fails settings validation.

## Chat history versus retrieval

The `ask` command is stateless: each invocation retrieves evidence for only
the question passed to it. The persisted `chat` command and web UI keep a
conversation session and pass up to `RAG_HISTORY_TURNS` recent complete turn
pairs to the answer model. With query rewriting disabled, this lets the model
interpret a follow-up in conversation, but **does not make the initial
retrieval query conversation-aware**.

For example:

```text
You: Which company did Ada found?
You: How many employees does it have?
```

On the second message, the default initial embedding and retrieval search use
the literal question, "How many employees does it have?" The answer model sees
recent conversation, but it can only answer from the retrieved passages. If
those passages do not contain the employee count, chat history alone cannot
provide the missing evidence.

When `RAG_REWRITE_ENABLED=true`, the application makes one bounded Ollama call
before retrieval. It asks for a standalone search query using the recent
history, for example "employee count of the company Ada founded." The original
question is still sent to the answer model. The rewrite is only the search
query; it is not treated as an answer or as evidence. This applies only when
chat history exists, so the first turn and stateless `ask` calls are unchanged.

With multi-hop enabled, the evidence-gap detector also sees the recent history
and first-pass evidence. It may use that context to propose one explicit
follow-up retrieval query after the initial search. That is a separate,
optional recovery step, subject to the stop rules below. Query rewriting and
second-hop retrieval can be measured independently; neither enables the other.

Use `chat` (or the web UI) when asking related questions in one persisted
session. Use `ask` for independent, one-off questions.

## Enable for testing

Use a local shell override:

```bash
RAG_MULTI_HOP_ENABLED=true RAG_MAX_HOPS=2 \
  uv run duckdb-knowledge-base ask "How many employees does Ada's company have?"
```

For Docker:

```bash
RAG_MULTI_HOP_ENABLED=true RAG_MAX_HOPS=2 \
  docker compose run --rm rag ask "How many employees does Ada's company have?"
```

For persisted chat:

```bash
RAG_REWRITE_ENABLED=true \
  uv run duckdb-knowledge-base chat --new
```

For chat with both query rewriting and the optional second hop:

```bash
RAG_REWRITE_ENABLED=true RAG_MULTI_HOP_ENABLED=true RAG_MAX_HOPS=2 \
  uv run duckdb-knowledge-base chat --new
```

To test only the optional second hop:

```bash
RAG_MULTI_HOP_ENABLED=true RAG_MAX_HOPS=2 \
  uv run duckdb-knowledge-base chat --new
```

The web UI also reads these variables from `.env` or Compose's environment.

## Runtime flow

For each question:

1. `RAGPipeline.ask()` validates the question and top-K value.
2. If rewriting is enabled and chat history exists, the query rewriter receives
   the latest question and bounded recent history. Otherwise, the original
   question is used as the search query.
3. The query embedder embeds that search query.
4. `ChunkStore` performs hybrid vector and BM25 retrieval using that query.
5. If multi-hop is enabled and `RAG_MAX_HOPS=2`, the evidence-gap detector
   receives:
   - the original, latest question;
   - bounded recent conversation history, if present;
   - the initial retrieved evidence.

   The detector sees the evidence retrieved by the initial query, which may be
   rewritten when `RAG_REWRITE_ENABLED=true`.
6. When the evidence-gap detector runs, it must return exactly:

```json
{
  "needs_second_hop": true,
  "follow_up_query": "population of the company founded by Ada",
  "reason": "The first retrieval identifies Ada's company but not population"
}
```

The application, not the model, decides whether to execute retrieval. It
does not accept arbitrary tools or commands.

## Evidence-gap detector

The detector uses the configured chat model. It is a bounded Ollama chat call
that asks for strict JSON. The implementation rejects:

- Ollama request or response errors;
- missing or extra JSON fields;
- non-boolean `needs_second_hop`;
- non-string `follow_up_query`;
- non-string `reason`;
- malformed or non-object JSON.

When validation fails, no follow-up retrieval occurs and the original question
continues to the normal answer model with the first retrieval evidence.

## Follow-up stop rules

The second retrieval is not executed unless all conditions pass:

- multi-hop is enabled;
- `RAG_MAX_HOPS=2`;
- an evidence-gap detector is available;
- `needs_second_hop` is true;
- `follow_up_query` is non-empty;
- follow-up length is at most `RAG_FOLLOW_UP_MAX_CHARS`;
- normalized follow-up text differs from both the original and initial
  retrieval queries;
- follow-up retrieval returns at least one unseen chunk ID;
- merged evidence fits the context budget.

If a follow-up returns only chunks already retrieved, it is not applied. If
the merged evidence exceeds the context budget, the follow-up is not applied.
The system cannot execute a third retrieval pass.

## Answer and provenance

The answer model sees:

- the original question;
- bounded conversation history;
- merged evidence, when a follow-up passes all stop rules.

The history is conversational context, not evidence. The prompt asks the
answer model to use only supplied retrieved passages for factual claims.

`Answer` includes:

- `text`;
- `sources`;
- `chunk_ids`;
- `rewritten_query`, when contextualized retrieval was used;
- `follow_up_query`, when a follow-up was actually executed;
- `context_chars`, the assembled context length before the answer generator's
  prompt-level truncation.

## Context budgeting

The context budget is a conservative character-based guard:

```text
budget = max(
    RAG_PROMPT_MIN_CHARS,
    (OLLAMA_NUM_CTX - OLLAMA_NUM_PREDICT)
        * RAG_PROMPT_CHARS_PER_TOKEN
)
```

This is not a tokenizer. It can differ from an exact Ollama prompt-token count.
It is an application guard intended to fail closed before a follow-up merge is
added to the answer context.

The answer model also receives Ollama's configured `OLLAMA_NUM_CTX` and
`OLLAMA_NUM_PREDICT` options. The answer generator truncates retrieved evidence
to the estimated remaining budget, but does not truncate the question or chat
history. `RAG_HISTORY_TURNS` limits history by turn-pair count, not character
count, so very long messages can still exceed the actual context window.

## Live evaluation

Compare conversation-aware retrieval against the same questions/history
retrieved using the raw latest question:

```bash
uv run duckdb-knowledge-base evaluate-chat \
  --corpus docs/evaluations/multi-hop-corpus.json
```

This comparison disables multi-hop on both sides so it isolates the effect of
query rewriting. It reports metric and latency deltas plus per-case history,
retrieved sources, answer, rewrite, follow-up, and latency details.

Separately, compare single-hop against the optional second-hop behavior:

```bash
uv run duckdb-knowledge-base evaluate-multi-hop \
  --corpus docs/evaluations/multi-hop-corpus.json
```

The command runs the same corpus with single-hop and feature-gated two-hop
settings. It reports:

- Recall@K;
- MRR;
- expected answer-term match rate;
- average latency;
- latency delta and percent change from single-hop;
- follow-up execution count;
- duplicate follow-up count (an executed follow-up matching the initial query);
- context-overflow count.

Both commands need a populated DuckDB index and reachable Ollama. They compare
in-process settings and do not change global defaults. The corpus contains
illustrative conversation histories and assumes the expected files named in
its `expected_sources`; adapt it to facts and filenames present in your index.
Source matching accepts either the exact source path or its filename.
Answer-term matching is a lexical smoke check, not an answer-correctness or
unsupported-claim judge. Inspect the emitted per-case answers and sources
against the original passages before drawing quality conclusions.

## Live test interpretation

The included fixture is a starting point, not a representative benchmark.
Treat activation as justified only if a broader measurement set demonstrates:

- improved source Recall@K or MRR;
- improved answer correctness;
- no unsupported-claim regression;
- no context overflow;
- no repeated or duplicate follow-ups;
- acceptable latency;
- no malformed evidence-gap regressions.

A slower two-hop run that does not execute a follow-up or improve source
metrics should remain disabled.

## Query rewriting controls and fallback

Query rewriting is experimental and disabled by default. It runs only when
`RAG_REWRITE_ENABLED=true` and a chat turn has history. Its controls are:

- `RAG_REWRITE_MAX_CHARS`: maximum accepted standalone query length (default
  `256`);
- `RAG_REWRITE_MAX_TOKENS`: rewrite response token budget (default `128`).

The rewriter receives no retrieved passages. It must return exactly one JSON
object with one string field, `standalone_query`. Malformed or unexpected JSON,
an empty or oversized result, or an Ollama request failure is logged and falls
back to the original question. Query rewriting adds one chat-model call for
eligible chat turns, so measure its quality and latency independently before
enabling it beyond local experiments. The prompt asks for the smallest change
needed to resolve references and to leave the question unchanged if the
reference is unclear; this is a model instruction, not a semantic guarantee.
