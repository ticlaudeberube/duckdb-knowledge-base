from dataclasses import dataclass

import ollama

from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ChatMessage, ChatService, ConversationStore
from duckdb_knowledge_base.embeddings import format_embedding_input
from duckdb_knowledge_base.protocols import AnswerGenerator, ChunkRetriever, QueryEmbedder
from duckdb_knowledge_base.store import ChunkRetrieverAdapter, ChunkStore


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]
    chunk_ids: list[int] | None = None


class OllamaQueryEmbedder:
    def __init__(self, host: str, model: str, dimensions: int) -> None:
        self._client = ollama.Client(host=host)
        self._model = model
        self._dimensions = dimensions

    def embed_query(self, text: str) -> list[float]:
        try:
            response = self._client.embed(
                model=self._model,
                input=format_embedding_input(text, self._model, "query"),
            )
        except (ollama.RequestError, ollama.ResponseError) as error:
            raise RuntimeError(
                f"Could not embed the query with Ollama model {self._model!r}: {error}"
            ) from error
        if not response.embeddings:
            raise RuntimeError(f"Ollama model {self._model!r} returned no query embedding")
        embedding = response.embeddings[0]
        if len(embedding) != self._dimensions:
            raise ValueError(
                f"Embedding model {self._model!r} returned a vector with "
                f"{len(embedding)} dimensions; expected {self._dimensions}"
            )
        return embedding


class OllamaAnswerGenerator:
    def __init__(
        self,
        host: str,
        model: str,
        prompt_min_chars: int,
        prompt_chars_per_token: int,
    ) -> None:
        self._client = ollama.Client(host=host)
        self._model = model
        self._prompt_min_chars = prompt_min_chars
        self._prompt_chars_per_token = prompt_chars_per_token

    def generate_answer(
        self,
        question: str,
        context: str,
        context_length: int,
        max_output_tokens: int,
        history: list[ChatMessage] | None = None,
    ) -> str:
        history_text = ""
        if history:
            history_text = "Recent conversation:\n" + "\n".join(
                f"{message.role}: {message.content}" for message in history
            )
        prompt_prefix = (
            "Answer using only the context below. If the context does not contain "
            "the answer, say so.\n\n"
        )
        prompt_budget_chars = max(
            self._prompt_min_chars,
            (context_length - max_output_tokens) * self._prompt_chars_per_token,
        )
        fixed_prompt_chars = len(prompt_prefix) + len(history_text) + len(question) + 32
        remaining_context_chars = max(0, prompt_budget_chars - fixed_prompt_chars)
        if len(context) > remaining_context_chars:
            context = context[:remaining_context_chars].rstrip()
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"{prompt_prefix}"
                            f"{history_text}\n\n"
                            f"Context:\n{context}\n\nQuestion: {question}"
                        ),
                    }
                ],
                options={
                    "num_ctx": context_length,
                    "num_predict": max_output_tokens,
                },
            )
        except (ollama.RequestError, ollama.ResponseError) as error:
            raise RuntimeError(
                f"Could not generate an answer with Ollama model {self._model!r}: {error}"
            ) from error
        return response.message.content


class RAGPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        retriever: ChunkRetriever,
        query_embedder: QueryEmbedder,
        answer_generator: AnswerGenerator,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._query_embedder = query_embedder
        self._answer_generator = answer_generator

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        history: list[ChatMessage] | None = None,
    ) -> Answer:
        if not question.strip():
            raise ValueError("Question must not be empty")
        top_k = top_k or self._settings.top_k
        if top_k < 1:
            raise ValueError("top_k must be positive")

        query_embedding = self._query_embedder.embed_query(question)
        results = self._retriever.search_with_ids(question, query_embedding, top_k)
        context = "\n\n---\n\n".join(
            f"Chunk {result.chunk_id}\nFile: {result.source}\n{result.content}"
            for result in results
        )
        text = self._answer_generator.generate_answer(
            question,
            context,
            self._settings.context_length,
            self._settings.max_output_tokens,
            history,
        )
        return Answer(
            text=text,
            sources=list(dict.fromkeys(result.source for result in results)),
            chunk_ids=[result.chunk_id for result in results],
        )


def create_rag_pipeline(settings: Settings, store: ChunkStore) -> RAGPipeline:
    return RAGPipeline(
        settings=settings,
        retriever=ChunkRetrieverAdapter(store),
        query_embedder=OllamaQueryEmbedder(
            settings.ollama_host,
            settings.embedding_model,
            settings.embedding_dimensions,
        ),
        answer_generator=OllamaAnswerGenerator(
            settings.ollama_host,
            settings.chat_model,
            settings.prompt_min_chars,
            settings.prompt_chars_per_token,
        ),
    )


def ask(
    question: str,
    settings: Settings,
    store: ChunkStore,
    top_k: int | None = None,
    *,
    query_embedder: QueryEmbedder | None = None,
    answer_generator: AnswerGenerator | None = None,
    retriever: ChunkRetriever | None = None,
) -> Answer:
    if not question.strip():
        raise ValueError("Question must not be empty")
    top_k = top_k or settings.top_k
    if top_k < 1:
        raise ValueError("top_k must be positive")

    query_embedder = query_embedder or OllamaQueryEmbedder(
        settings.ollama_host,
        settings.embedding_model,
        settings.embedding_dimensions,
    )
    retriever = retriever or store
    answer_generator = answer_generator or OllamaAnswerGenerator(
        settings.ollama_host,
        settings.chat_model,
        settings.prompt_min_chars,
        settings.prompt_chars_per_token,
    )
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        query_embedder=query_embedder,
        answer_generator=answer_generator,
    )
    return pipeline.ask(question, top_k)


def ask_chat(
    session_id: str,
    question: str,
    settings: Settings,
    conversation_store: ConversationStore,
    chunk_store: ChunkStore,
    top_k: int | None = None,
    *,
    pipeline: RAGPipeline | None = None,
) -> Answer:
    pipeline = pipeline or create_rag_pipeline(settings, chunk_store)
    chat_service = ChatService(conversation_store, pipeline)
    return chat_service.ask(
        session_id,
        question,
        top_k,
        settings.history_turns,
    )
