import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ChatService, ConversationStore
from duckdb_knowledge_base.protocols import (
    AnswerGenerator,
    ChatHistoryMessage,
    ChunkRetriever,
    EvidenceGapDetector,
    QueryEmbedder,
    QueryRewriter,
)
from duckdb_knowledge_base.providers import (
    EvidenceGap,
    OllamaAnswerGenerator,
    OllamaEvidenceGapDetector,
    OllamaQueryEmbedder,
    OllamaQueryRewriter,
)
from duckdb_knowledge_base.store import ChunkRetrieverAdapter, ChunkSearchResult, ChunkStore
from duckdb_knowledge_base.telemetry import RunTelemetry

__all__ = [
    "Answer",
    "EvidenceGap",
    "OllamaAnswerGenerator",
    "OllamaEvidenceGapDetector",
    "OllamaQueryEmbedder",
    "OllamaQueryRewriter",
    "RAGPipeline",
    "ask",
    "ask_chat",
    "create_rag_pipeline",
]


def _assemble_context(results: Sequence[ChunkSearchResult]) -> str:
    """Join retrieved passages into the prompt context block."""
    return "\n\n---\n\n".join(
        f"Chunk {result.chunk_id}\nFile: {result.source}\n{result.content}" for result in results
    )


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]
    chunk_ids: list[int] | None = None
    follow_up_query: str | None = None
    context_chars: int | None = None
    rewritten_query: str | None = None
    telemetry: dict[str, Any] | None = None


class RAGPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        retriever: ChunkRetriever,
        query_embedder: QueryEmbedder,
        answer_generator: AnswerGenerator,
        evidence_gap_detector: EvidenceGapDetector | None = None,
        query_rewriter: QueryRewriter | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._query_embedder = query_embedder
        self._answer_generator = answer_generator
        self._evidence_gap_detector = evidence_gap_detector
        self._query_rewriter = query_rewriter

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        history: Sequence[ChatHistoryMessage] | None = None,
    ) -> Answer:
        if not question.strip():
            raise ValueError("Question must not be empty")
        top_k = top_k or self._settings.top_k
        if top_k < 1:
            raise ValueError("top_k must be positive")

        telemetry = RunTelemetry()

        retrieval_query = question
        if (
            getattr(self._settings, "rewrite_enabled", False)
            and history
            and self._query_rewriter is not None
        ):
            candidate = self._query_rewriter.rewrite(question, history)
            max_chars = getattr(self._settings, "rewrite_max_chars", 256)
            normalized_candidate = (
                re.sub(r"\W+", " ", candidate.lower()).strip() if isinstance(candidate, str) else ""
            )
            normalized_question = re.sub(r"\W+", " ", question.lower()).strip()
            if (
                isinstance(candidate, str)
                and candidate
                and len(candidate) <= max_chars
                and normalized_candidate
                and normalized_candidate != normalized_question
            ):
                retrieval_query = candidate

        with telemetry.measure("query_embed_ms"):
            query_embedding = self._query_embedder.embed_query(retrieval_query)
        with telemetry.measure("vector_fts_ms"):
            results = self._retriever.search_with_ids(retrieval_query, query_embedding, top_k)
        telemetry.record_counter("candidate_count", len(results))
        follow_up_query = None
        if (
            getattr(self._settings, "multi_hop_enabled", False)
            and getattr(self._settings, "max_hops", 1) >= 2
            and self._evidence_gap_detector is not None
        ):
            initial_context = _assemble_context(results)
            with telemetry.measure("evidence_gap_ms"):
                gap = self._evidence_gap_detector.detect(question, history, initial_context)
            if (
                gap is not None
                and gap.needs_second_hop
                and isinstance(gap.follow_up_query, str)
                and gap.follow_up_query
            ):
                candidate = gap.follow_up_query
                normalized_candidate = re.sub(r"\W+", " ", candidate.lower()).strip()
                normalized_question = re.sub(r"\W+", " ", question.lower()).strip()
                normalized_retrieval_query = re.sub(r"\W+", " ", retrieval_query.lower()).strip()
                if (
                    len(candidate) <= self._settings.follow_up_max_chars
                    and normalized_candidate
                    and normalized_candidate
                    not in {normalized_question, normalized_retrieval_query}
                ):
                    with telemetry.measure("query_embed_ms"):
                        follow_up_embedding = self._query_embedder.embed_query(candidate)
                    with telemetry.measure("vector_fts_ms"):
                        follow_up_results = self._retriever.search_with_ids(
                            candidate,
                            follow_up_embedding,
                            top_k,
                        )
                    first_chunk_ids = {result.chunk_id for result in results}
                    unseen_results = [
                        result
                        for result in follow_up_results
                        if result.chunk_id not in first_chunk_ids
                    ]
                    if unseen_results:
                        merged_by_id = {
                            result.chunk_id: result for result in [*results, *unseen_results]
                        }
                        merged_results = list(merged_by_id.values())
                        merged_context = _assemble_context(merged_results)
                        prompt_budget_chars = max(
                            self._settings.prompt_min_chars,
                            (self._settings.context_length - self._settings.max_output_tokens)
                            * self._settings.prompt_chars_per_token,
                        )
                        if len(merged_context) <= prompt_budget_chars:
                            results = merged_results
                            follow_up_query = candidate
        context = _assemble_context(results)
        telemetry.record_counter("final_context_chars", len(context))
        with telemetry.measure("llm_generate_ms"):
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
            follow_up_query=follow_up_query,
            context_chars=len(context),
            rewritten_query=retrieval_query if retrieval_query != question else None,
            telemetry=telemetry.to_dict(),
        )


def create_rag_pipeline(settings: Settings, store: ChunkStore) -> RAGPipeline:
    evidence_gap_detector = OllamaEvidenceGapDetector(
        settings.ollama_host,
        settings.chat_model,
        settings.max_output_tokens,
    )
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
        evidence_gap_detector=evidence_gap_detector,
        query_rewriter=OllamaQueryRewriter(
            settings.ollama_host,
            settings.chat_model,
            settings.rewrite_max_chars,
            settings.rewrite_max_tokens,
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
    evidence_gap_detector: EvidenceGapDetector | None = None,
    query_rewriter: QueryRewriter | None = None,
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
        evidence_gap_detector=evidence_gap_detector,
        query_rewriter=query_rewriter,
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
