# Multi-Hop Retrieval Usage

This guide describes the implemented optional evidence-gap second-hop flow.
It does not describe query rewriting. Rewriting is deferred.

## Current behavior

The application has two retrieval modes:

1. **Single-hop:** one embedding, one hybrid retrieval pass, one answer.
2. **Feature-gated two-hop:** one initial retrieval pass, an evidence-gap
   decision, and at most one follow-up retrieval pass.

The default is single-hop:

```env
RAG_MULTI_HOP_ENABLED=false
RAG_MAX_HOPS=1
RAG_FOLLOW_UP_MAX_CHARS=256
```

Do not set `RAG_MAX_HOPS` to more than `2`. The implementation permits only
`1` or `2`; a value of `10` is invalid and fails settings validation.

## Chat history versus retrieval

The `ask` command is stateless: each invocation retrieves evidence for only
the question passed to it. The persisted `chat` command and web UI keep a
conversation session and pass up to `RAG_HISTORY_TURNS` recent complete turn
pairs to the answer model. This lets the model interpret a follow-up in
conversation, but **does not make the initial retrieval query
conversation-aware**.

For example:

```text
You: Which company did Ada found?
You: How many employees does it have?
```

On the second message, the initial embedding and retrieval search use the
literal question, "How many employees does it have?" They do not automatically
replace "it" with the company name from the earlier turn. The answer model sees
the recent conversation, but it can only answer from the retrieved passages.
If those passages do not contain the employee count, chat history alone cannot
provide the missing evidence.

With multi-hop enabled, the evidence-gap detector also sees the recent history
and first-pass evidence. It may use that context to propose one explicit
follow-up retrieval query, such as "employee count of the company Ada founded."
That is a bounded recovery step, not a rewrite of the initial question: it is
optional, runs only when the detector identifies an evidence gap, and is
subject to the stop rules below. With the default single-hop settings, no such
history-informed retrieval occurs.

Use `chat` (or the web UI) when asking related questions in one persisted
session. Use `ask` for independent, one-off questions. Query rewriting or
contextualizing each new chat question before its initial retrieval is not
implemented; it remains separate from the optional second-hop feature.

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
RAG_MULTI_HOP_ENABLED=true RAG_MAX_HOPS=2 \
  uv run duckdb-knowledge-base chat --new
```

The web UI also reads these variables from `.env` or Compose's environment.

## Runtime flow

For each question:

1. `RAGPipeline.ask()` validates the question and top-K value.
2. The query embedder creates a query embedding.
3. `ChunkStore` performs hybrid vector and BM25 retrieval.
4. The answer source and initial context are assembled.
5. If multi-hop is enabled and `RAG_MAX_HOPS=2`, the evidence-gap detector
   receives:
   - the original question;
   - bounded recent conversation history, if present;
   - the initial retrieved evidence.

   The initial embedding and retrieval still use only the original question.
   History is available to the detector for deciding whether to request its
   single follow-up; it is not used to rewrite the first-pass query.
6. The detector must return exactly:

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
- normalized follow-up text differs from the original question;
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
- `follow_up_query`, when a follow-up was actually executed;
- `context_chars`, for evaluation and context-budget inspection.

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
`OLLAMA_NUM_PREDICT` options.

## Live evaluation

Run the fixed A/B corpus:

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
- follow-up execution count;
- duplicate follow-up count;
- context-overflow count.

The CLI needs a populated DuckDB index and reachable Ollama. The evaluator
does not enable two-hop globally; it compares the in-process settings.

## Live test interpretation

The current small fixture is not sufficient for global activation. Treat
activation as justified only if a broader measurement set demonstrates:

- improved source Recall@K or MRR;
- improved answer correctness;
- no unsupported-claim regression;
- no context overflow;
- no repeated or duplicate follow-ups;
- acceptable latency;
- no malformed evidence-gap regressions.

A slower two-hop run that does not execute a follow-up or improve source
metrics should remain disabled.

## Query rewriting

Query rewriting is not implemented. The evidence-gap detector proposes the
follow-up query directly and the application validates it. A rewrite stage
would add another Ollama call and should remain separate until measured
two-hop behavior is stable.
