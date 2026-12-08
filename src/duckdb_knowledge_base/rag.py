import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from duckdb_knowledge_base.cache import DuckDBSemanticCache
from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ChatService, ConversationStore
from duckdb_knowledge_base.protocols import (
    AnswerGenerator,
    ChatHistoryMessage,
    ChunkRetriever,
    EvidenceGapDetector,
    PassageReranker,
    QueryCache,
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
from duckdb_knowledge_base.reranking import FastEmbedReranker
from duckdb_knowledge_base.store import (
    ChunkRetrieverAdapter,
    ChunkSearchResult,
    ChunkStore,
    RetrievalFilter,
)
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
    cached: bool = False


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
        query_cache: QueryCache | None = None,
        reranker: PassageReranker | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._query_embedder = query_embedder
        self._answer_generator = answer_generator
        self._evidence_gap_detector = evidence_gap_detector
        self._query_rewriter = query_rewriter
        self._query_cache = query_cache
        self._reranker = reranker

    def _search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        filters: RetrievalFilter | None,
    ) -> list[ChunkSearchResult]:
        if filters is None:
            return self._retriever.search_with_ids(query, query_embedding, top_k)
        return self._retriever.search_with_ids(query, query_embedding, top_k, filters)

    def _rerank(
        self,
        query: str,
        results: list[ChunkSearchResult],
        top_k: int,
        telemetry: RunTelemetry,
    ) -> list[ChunkSearchResult]:
        if self._reranker is None:
            return results[:top_k]
        with telemetry.measure("rerank_ms"):
            return self._reranker.rerank(query, results, top_k)

    def _context_within_budget(
        self,
        results: Sequence[ChunkSearchResult],
        question: str,
        history: Sequence[ChatHistoryMessage] | None,
    ) -> str:
        context = _assemble_context(results)
        history_text = ""
        if history:
            history_text = "Recent conversation:\n" + "\n".join(
                f"{message.role}: {message.content}" for message in history
            )
        prompt_budget_chars = max(
            self._settings.prompt_min_chars,
            (self._settings.context_length - self._settings.max_output_tokens)
            * self._settings.prompt_chars_per_token,
        )
        fixed_chars = 80 + len(history_text) + len(question) + 32
        context_limit = max(0, prompt_budget_chars - fixed_chars)
        return context[:context_limit].rstrip()

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        history: Sequence[ChatHistoryMessage] | None = None,
        *,
        filters: RetrievalFilter | None = None,
        use_cache: bool = True,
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

        active_filters = filters
        if active_filters is None and getattr(self._settings, "metadata_filter_enabled", False):
            active_filters = RetrievalFilter(
                min_quality=self._settings.default_min_query_quality,
            )

        with telemetry.measure("query_embed_ms"):
            query_embedding = self._query_embedder.embed_query(retrieval_query)

        cache_eligible = (
            use_cache
            and self._query_cache is not None
            and (not history or retrieval_query != question)
        )
        corpus_version: str | None = None
        filter_key = active_filters.cache_key() if active_filters is not None else "none"
        cache_model_name = str(getattr(self._settings, "chat_model", ""))
        if getattr(self._settings, "rerank_enabled", False):
            cache_model_name += (
                f"|rerank={getattr(self._settings, 'rerank_model', '')}"
                f"|rerank_min={getattr(self._settings, 'rerank_min_score', None)}"
            )
        cache_model_name += (
            f"|rrf_min={getattr(self._settings, 'rrf_min_score', 0.0)}"
            f"|ctx={self._settings.context_length}"
            f"|predict={self._settings.max_output_tokens}"
        )
        if cache_eligible:
            with telemetry.measure("cache_lookup_ms"):
                corpus_version = self._query_cache.corpus_version()
                cached = self._query_cache.lookup(
                    query_text=retrieval_query,
                    query_embedding=query_embedding,
                    corpus_version=corpus_version,
                    model_name=cache_model_name,
                    top_k=top_k,
                    filter_key=filter_key,
                )
            if cached is not None:
                telemetry.record_counter("cache_hit", True)
                telemetry.record_counter("candidate_count", 0)
                telemetry.record_counter("final_context_chars", 0)
                return Answer(
                    text=cached.text,
                    sources=cached.sources,
                    chunk_ids=cached.chunk_ids,
                    context_chars=0,
                    rewritten_query=retrieval_query if retrieval_query != question else None,
                    telemetry=telemetry.to_dict(),
                    cached=True,
                )
            telemetry.record_counter("cache_hit", False)

        retrieval_top_k = top_k
        if self._reranker is not None:
            retrieval_top_k = max(
                top_k,
                int(getattr(self._settings, "rerank_top_n", top_k)),
            )
        with telemetry.measure("vector_fts_ms"):
            results = self._search(
                retrieval_query,
                query_embedding,
                retrieval_top_k,
                active_filters,
            )
        telemetry.record_counter("candidate_count", len(results))
        results = self._rerank(retrieval_query, results, top_k, telemetry)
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
                        follow_up_results = self._search(
                            candidate,
                            follow_up_embedding,
                            retrieval_top_k,
                            active_filters,
                        )
                    follow_up_results = self._rerank(
                        candidate,
                        follow_up_results,
                        top_k,
                        telemetry,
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
                        merged_context = self._context_within_budget(
                            merged_results,
                            question,
                            history,
                        )
                        if len(_assemble_context(merged_results)) == len(merged_context):
                            results = merged_results
                            follow_up_query = candidate
        context = self._context_within_budget(results, question, history)
        telemetry.record_counter("final_context_chars", len(context))
        with telemetry.measure("llm_generate_ms"):
            text = self._answer_generator.generate_answer(
                question,
                context,
                self._settings.context_length,
                self._settings.max_output_tokens,
                history,
            )
        answer = Answer(
            text=text,
            sources=list(dict.fromkeys(result.source for result in results)),
            chunk_ids=[result.chunk_id for result in results],
            follow_up_query=follow_up_query,
            context_chars=len(context),
            rewritten_query=retrieval_query if retrieval_query != question else None,
            telemetry=telemetry.to_dict(),
        )
        if cache_eligible and corpus_version is not None:
            self._query_cache.store(
                query_text=retrieval_query,
                query_embedding=query_embedding,
                corpus_version=corpus_version,
                model_name=cache_model_name,
                top_k=top_k,
                filter_key=filter_key,
                answer_text=text,
                sources=answer.sources,
                chunk_ids=answer.chunk_ids,
            )
        return answer


def create_rag_pipeline(settings: Settings, store: ChunkStore) -> RAGPipeline:
    evidence_gap_detector = OllamaEvidenceGapDetector(
        settings.ollama_host,
        settings.chat_model,
        settings.max_output_tokens,
    )
    query_cache = (
        DuckDBSemanticCache(
            store,
            similarity_threshold=getattr(settings, "cache_similarity_threshold", 0.96),
            max_entries=getattr(settings, "cache_max_entries", 500),
        )
        if getattr(settings, "cache_enabled", False)
        else None
    )
    reranker = (
        FastEmbedReranker(
            settings.rerank_model,
            getattr(settings, "rerank_min_score", None),
        )
        if getattr(settings, "rerank_enabled", False)
        else None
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
        query_cache=query_cache,
        reranker=reranker,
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
    filters: RetrievalFilter | None = None,
    use_cache: bool = True,
    query_cache: QueryCache | None = None,
    reranker: PassageReranker | None = None,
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
    if query_cache is None and getattr(settings, "cache_enabled", False):
        query_cache = DuckDBSemanticCache(
            store,
            similarity_threshold=settings.cache_similarity_threshold,
            max_entries=settings.cache_max_entries,
        )
    if reranker is None and getattr(settings, "rerank_enabled", False):
        reranker = FastEmbedReranker(settings.rerank_model, settings.rerank_min_score)
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        query_embedder=query_embedder,
        answer_generator=answer_generator,
        evidence_gap_detector=evidence_gap_detector,
        query_rewriter=query_rewriter,
        query_cache=query_cache,
        reranker=reranker,
    )
    return pipeline.ask(question, top_k, filters=filters, use_cache=use_cache)


def ask_chat(
    session_id: str,
    question: str,
    settings: Settings,
    conversation_store: ConversationStore,
    chunk_store: ChunkStore,
    top_k: int | None = None,
    *,
    pipeline: RAGPipeline | None = None,
    filters: RetrievalFilter | None = None,
    use_cache: bool = True,
) -> Answer:
    pipeline = pipeline or create_rag_pipeline(settings, chunk_store)
    chat_service = ChatService(conversation_store, pipeline)
    return chat_service.ask(
        session_id,
        question,
        top_k,
        settings.history_turns,
        filters=filters,
        use_cache=use_cache,
    )
