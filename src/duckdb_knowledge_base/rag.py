from dataclasses import dataclass

import ollama

from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.embeddings import format_embedding_input
from duckdb_knowledge_base.store import ChunkStore


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]
    chunk_ids: list[int] | None = None


def ask(question: str, settings: Settings, store: ChunkStore, top_k: int = 6) -> Answer:
    if not question.strip():
        raise ValueError("Question must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    client = ollama.Client(host=settings.ollama_host)
    try:
        embedding_response = client.embed(
            model=settings.embedding_model,
            input=format_embedding_input(question, settings.embedding_model, "query"),
        )
    except (ollama.RequestError, ollama.ResponseError) as error:
        raise RuntimeError(
            f"Could not embed the query with Ollama model {settings.embedding_model!r}: {error}"
        ) from error
    embeddings = embedding_response.embeddings
    if not embeddings:
        raise RuntimeError(f"Ollama model {settings.embedding_model!r} returned no query embedding")
    query_embedding = embeddings[0]
    if len(query_embedding) != settings.embedding_dimensions:
        raise ValueError(
            f"Embedding model {settings.embedding_model!r} returned a vector with "
            f"{len(query_embedding)} dimensions; expected {settings.embedding_dimensions}"
        )
    results = store.search_with_ids(question, query_embedding, top_k)
    context = "\n\n---\n\n".join(
        f"Chunk {chunk_id}\nFile: {source}\n{content}"
        for chunk_id, source, content, _score in (
            (result.chunk_id, result.source, result.content, result.score) for result in results
        )
    )
    try:
        response = client.chat(
            model=settings.chat_model,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Answer using only the context below. If the context does not contain "
                        "the answer, say so.\n\n"
                        f"Context:\n{context}\n\nQuestion: {question}"
                    ),
                }
            ],
            options={
                "num_ctx": settings.context_length,
                "num_predict": settings.max_output_tokens,
            },
        )
    except (ollama.RequestError, ollama.ResponseError) as error:
        raise RuntimeError(
            f"Could not generate an answer with Ollama model {settings.chat_model!r}: {error}"
        ) from error
    return Answer(
        text=response.message.content,
        sources=list(dict.fromkeys(result.source for result in results)),
        chunk_ids=[result.chunk_id for result in results],
    )
