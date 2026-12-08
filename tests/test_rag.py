from types import SimpleNamespace

import ollama
import pytest

from duckdb_knowledge_base.rag import (
    Answer,
    EvidenceGap,
    OllamaQueryRewriter,
    RAGPipeline,
    ask,
)
from duckdb_knowledge_base.store import ChunkSearchResult


def test_ask_records_retrieval_telemetry_stages_and_counters():
    class FakeEmbedder:
        def embed_query(self, _text):
            return [1.0, 0.0, 0.0]

    class FakeRetriever:
        def search_with_ids(self, _query, _embedding, _top_k):
            return [
                ChunkSearchResult(
                    chunk_id=11,
                    source="/docs/telemetry.pdf",
                    content="Measured passage",
                    score=0.9,
                )
            ]

    class FakeGenerator:
        def generate_answer(self, *_args, **_kwargs):
            return "Measured answer"

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        multi_hop_enabled=False,
        max_hops=1,
        follow_up_max_chars=256,
    )
    pipeline = RAGPipeline(
        settings=settings,
        retriever=FakeRetriever(),
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
    )

    answer = pipeline.ask("Question")

    assert answer.telemetry is not None
    stage_ms = answer.telemetry["stage_ms"]
    assert set(stage_ms) == {"query_embed_ms", "vector_fts_ms", "llm_generate_ms"}
    assert all(value >= 0.0 for value in stage_ms.values())
    counters = answer.telemetry["counters"]
    assert counters["candidate_count"] == 1
    assert counters["final_context_chars"] == answer.context_chars


def test_ask_records_evidence_gap_stage_for_multi_hop_runs():
    class FakeEmbedder:
        def embed_query(self, _text):
            return [1.0, 0.0, 0.0]

    class FakeRetriever:
        def search_with_ids(self, _query, _embedding, _top_k):
            return [
                ChunkSearchResult(
                    chunk_id=1,
                    source="/docs/first.pdf",
                    content="Complete answer",
                    score=0.9,
                )
            ]

    class FakeDetector:
        def detect(self, _question, _history, _evidence):
            return EvidenceGap(True, "What else is in the evidence?")

    class FakeGenerator:
        def generate_answer(self, *_args, **_kwargs):
            return "Complete answer"

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        multi_hop_enabled=True,
        max_hops=2,
        follow_up_max_chars=256,
    )
    pipeline = RAGPipeline(
        settings=settings,
        retriever=FakeRetriever(),
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
        evidence_gap_detector=FakeDetector(),
    )

    answer = pipeline.ask("Question")

    assert "evidence_gap_ms" in answer.telemetry["stage_ms"]
    assert answer.telemetry["stage_ms"]["query_embed_ms"] >= 0.0


def test_ask_returns_chunk_provenance(monkeypatch):
    class FakeClient:
        def embed(self, **_kwargs):
            return SimpleNamespace(embeddings=[[1.0, 0.0, 0.0]])

        def chat(self, **_kwargs):
            return SimpleNamespace(message=SimpleNamespace(content="Grounded answer"))

    class FakeStore:
        def search_with_ids(self, _question, _embedding, _top_k):
            return [
                ChunkSearchResult(
                    chunk_id=42,
                    source="/docs/guide.pdf",
                    content="Relevant passage",
                    score=0.9,
                )
            ]

    monkeypatch.setattr(
        "duckdb_knowledge_base.providers.ollama.Client", lambda **_kwargs: FakeClient()
    )

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=3,
        chat_model="test-chat",
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        top_k=6,
    )

    answer = ask("Question", settings, FakeStore())

    assert isinstance(answer, Answer)
    assert answer.text == "Grounded answer"
    assert answer.sources == ["/docs/guide.pdf"]
    assert answer.chunk_ids == [42]


def test_ask_reports_ollama_embedding_failure(monkeypatch):
    class FakeClient:
        def embed(self, **_kwargs):
            raise ollama.RequestError("Ollama unavailable")

    monkeypatch.setattr(
        "duckdb_knowledge_base.providers.ollama.Client", lambda **_kwargs: FakeClient()
    )

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=3,
        chat_model="test-chat",
        top_k=6,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
    )

    with pytest.raises(RuntimeError, match="Could not embed the query"):
        ask("Question", settings, object())


def test_ask_reports_ollama_chat_failure(monkeypatch):
    class FakeClient:
        def embed(self, **_kwargs):
            return SimpleNamespace(embeddings=[[1.0, 0.0, 0.0]])

        def chat(self, **_kwargs):
            raise ollama.ResponseError("Model unavailable", status_code=503)

    class FakeStore:
        def search_with_ids(self, _question, _embedding, _top_k):
            return []

    monkeypatch.setattr(
        "duckdb_knowledge_base.providers.ollama.Client", lambda **_kwargs: FakeClient()
    )

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=3,
        chat_model="test-chat",
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        top_k=6,
    )

    with pytest.raises(RuntimeError, match="Could not generate an answer"):
        ask("Question", settings, FakeStore())


def test_ask_accepts_injected_query_embedder_answer_generator_and_retriever():
    class FakeEmbedder:
        def embed_query(self, text):
            assert text == "Question"
            return [1.0, 0.0, 0.0]

    class FakeGenerator:
        def generate_answer(
            self,
            question,
            context,
            context_length,
            max_output_tokens,
            history=None,
        ):
            assert question == "Question"
            assert "Relevant passage" in context
            assert context_length == 4096
            assert max_output_tokens == 512
            return "Injected answer"

    class FakeRetriever:
        def search_with_ids(self, query, embedding, top_k):
            assert query == "Question"
            assert embedding == [1.0, 0.0, 0.0]
            assert top_k == 2
            return [
                ChunkSearchResult(
                    chunk_id=7,
                    source="/docs/injected.pdf",
                    content="Relevant passage",
                    score=0.95,
                )
            ]

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=3,
        chat_model="test-chat",
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        top_k=6,
    )

    answer = ask(
        "Question",
        settings,
        object(),
        top_k=2,
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
        retriever=FakeRetriever(),
    )

    assert answer.text == "Injected answer"
    assert answer.sources == ["/docs/injected.pdf"]
    assert answer.chunk_ids == [7]


def test_multi_hop_pipeline_performs_one_unseen_chunk_follow_up():
    class FakeEmbedder:
        def embed_query(self, text):
            return [1.0, 0.0, 0.0]

    class FakeRetriever:
        def __init__(self):
            self.calls = []

        def search_with_ids(self, query, embedding, top_k):
            self.calls.append(query)
            if len(self.calls) == 1:
                return [
                    ChunkSearchResult(
                        chunk_id=1,
                        source="/docs/first.pdf",
                        content="Ada founded Example Corp.",
                        score=0.9,
                    )
                ]
            return [
                ChunkSearchResult(
                    chunk_id=1,
                    source="/docs/first.pdf",
                    content="Ada founded Example Corp.",
                    score=0.9,
                ),
                ChunkSearchResult(
                    chunk_id=2,
                    source="/docs/second.pdf",
                    content="Example Corp has 500 employees.",
                    score=0.8,
                ),
            ]

    class FakeDetector:
        def detect(self, question, history, evidence):
            return EvidenceGap(
                needs_second_hop=True,
                follow_up_query="How many employees does Example Corp have?",
            )

    class FakeGenerator:
        def generate_answer(
            self,
            question,
            context,
            context_length,
            max_output_tokens,
            history=None,
        ):
            assert "500 employees" in context
            return "Example Corp has 500 employees."

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        multi_hop_enabled=True,
        max_hops=2,
        follow_up_max_chars=256,
    )
    retriever = FakeRetriever()
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
        evidence_gap_detector=FakeDetector(),
    )

    answer = pipeline.ask("How many employees does Ada's company have?")

    assert len(retriever.calls) == 2
    assert answer.follow_up_query == "How many employees does Example Corp have?"
    assert answer.chunk_ids == [1, 2]


def test_multi_hop_pipeline_stops_when_follow_up_has_no_unseen_chunk():
    class FakeEmbedder:
        def embed_query(self, text):
            return [1.0, 0.0, 0.0]

    class FakeRetriever:
        def __init__(self):
            self.calls = 0

        def search_with_ids(self, query, embedding, top_k):
            self.calls += 1
            return [
                ChunkSearchResult(
                    chunk_id=1,
                    source="/docs/first.pdf",
                    content="Complete answer",
                    score=0.9,
                )
            ]

    class FakeDetector:
        def detect(self, question, history, evidence):
            return EvidenceGap(
                needs_second_hop=True,
                follow_up_query="What else is already in the evidence?",
            )

    class FakeGenerator:
        def generate_answer(
            self,
            question,
            context,
            context_length,
            max_output_tokens,
            history=None,
        ):
            return "Complete answer"

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        multi_hop_enabled=True,
        max_hops=2,
        follow_up_max_chars=256,
    )
    retriever = FakeRetriever()
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
        evidence_gap_detector=FakeDetector(),
    )

    answer = pipeline.ask("Question")

    assert retriever.calls == 2
    assert answer.follow_up_query is None


def test_chat_rewrites_retrieval_query_but_answers_original_question():
    history = [SimpleNamespace(role="assistant", content="Ada founded Example Corp.")]

    class FakeRewriter:
        def rewrite(self, question, received_history):
            assert question == "How many employees does it have?"
            assert received_history == history
            return "employee count of Example Corp"

    class FakeEmbedder:
        def embed_query(self, query):
            assert query == "employee count of Example Corp"
            return [1.0, 0.0, 0.0]

    class FakeRetriever:
        def search_with_ids(self, query, _embedding, _top_k):
            assert query == "employee count of Example Corp"
            return [
                ChunkSearchResult(
                    chunk_id=8,
                    source="/docs/employees.pdf",
                    content="Example Corp has 500 employees.",
                    score=0.9,
                )
            ]

    class FakeGenerator:
        def generate_answer(
            self,
            question,
            context,
            _context_length,
            _max_output_tokens,
            received_history=None,
        ):
            assert question == "How many employees does it have?"
            assert received_history == history
            assert "500 employees" in context
            return "It has 500 employees."

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        rewrite_enabled=True,
        rewrite_max_chars=256,
        multi_hop_enabled=False,
        max_hops=1,
        follow_up_max_chars=256,
    )
    pipeline = RAGPipeline(
        settings=settings,
        retriever=FakeRetriever(),
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
        query_rewriter=FakeRewriter(),
    )

    answer = pipeline.ask("How many employees does it have?", history=history)

    assert answer.text == "It has 500 employees."
    assert answer.rewritten_query == "employee count of Example Corp"


def test_chat_does_not_rewrite_without_history_or_for_duplicate_output():
    class FakeRewriter:
        def __init__(self, result):
            self.result = result
            self.calls = 0

        def rewrite(self, _question, _history):
            self.calls += 1
            return self.result

    class FakeEmbedder:
        def embed_query(self, _query):
            return [1.0, 0.0, 0.0]

    class FakeRetriever:
        def __init__(self):
            self.queries = []

        def search_with_ids(self, query, _embedding, _top_k):
            self.queries.append(query)
            return []

    class FakeGenerator:
        def generate_answer(self, *_args, **_kwargs):
            return "No relevant evidence."

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        rewrite_enabled=True,
        rewrite_max_chars=256,
        multi_hop_enabled=False,
        max_hops=1,
        follow_up_max_chars=256,
    )
    history = [SimpleNamespace(role="user", content="Question")]

    for candidate, received_history in (
        ("Standalone question", None),
        (" How many employees does it have? ", history),
    ):
        rewriter = FakeRewriter(candidate)
        retriever = FakeRetriever()
        pipeline = RAGPipeline(
            settings=settings,
            retriever=retriever,
            query_embedder=FakeEmbedder(),
            answer_generator=FakeGenerator(),
            query_rewriter=rewriter,
        )

        answer = pipeline.ask("How many employees does it have?", history=received_history)

        assert rewriter.calls == (1 if received_history else 0)
        assert retriever.queries == ["How many employees does it have?"]
        assert answer.rewritten_query is None


def test_ollama_query_rewriter_validates_structured_output(monkeypatch, caplog):
    class FakeClient:
        def chat(self, **kwargs):
            assert kwargs["format"] == "json"
            assert kwargs["options"]["num_predict"] == 32
            assert "Make the smallest change necessary" in kwargs["messages"][0]["content"]
            return SimpleNamespace(
                message=SimpleNamespace(
                    content='{"standalone_query":"employee count of Example Corp"}'
                )
            )

    monkeypatch.setattr(
        "duckdb_knowledge_base.providers.ollama.Client", lambda **_kwargs: FakeClient()
    )
    rewriter = OllamaQueryRewriter(
        "http://localhost:11434",
        "test-chat",
        max_chars=64,
        max_output_tokens=32,
    )

    assert (
        rewriter.rewrite(
            "How many employees does it have?",
            [SimpleNamespace(role="assistant", content="Ada founded Example Corp.")],
        )
        == "employee count of Example Corp"
    )

    class MalformedClient:
        def chat(self, **_kwargs):
            return SimpleNamespace(message=SimpleNamespace(content='{"query":"not valid"}'))

    monkeypatch.setattr(
        "duckdb_knowledge_base.providers.ollama.Client",
        lambda **_kwargs: MalformedClient(),
    )
    malformed_rewriter = OllamaQueryRewriter(
        "http://localhost:11434",
        "test-chat",
        max_chars=64,
        max_output_tokens=32,
    )

    assert malformed_rewriter.rewrite("Question?", []) is None
    assert "unexpected JSON shape" in caplog.text


def test_ollama_query_rewriter_logs_and_falls_back_on_request_failure(monkeypatch, caplog):
    class FailedClient:
        def chat(self, **_kwargs):
            raise ollama.RequestError("Ollama unavailable")

    monkeypatch.setattr(
        "duckdb_knowledge_base.providers.ollama.Client",
        lambda **_kwargs: FailedClient(),
    )
    rewriter = OllamaQueryRewriter(
        "http://localhost:11434",
        "test-chat",
        max_chars=64,
        max_output_tokens=32,
    )

    assert rewriter.rewrite("How many employees does it have?", []) is None
    assert "Could not rewrite chat question" in caplog.text


def test_multi_hop_does_not_repeat_the_rewritten_initial_query():
    class FakeEmbedder:
        def embed_query(self, _query):
            return [1.0, 0.0, 0.0]

    class FakeRewriter:
        def rewrite(self, _question, _history):
            return "employee count of Example Corp"

    class FakeRetriever:
        def __init__(self):
            self.calls = []

        def search_with_ids(self, query, _embedding, _top_k):
            self.calls.append(query)
            return [
                ChunkSearchResult(
                    chunk_id=1,
                    source="/docs/employees.pdf",
                    content="Example Corp has 500 employees.",
                    score=0.9,
                )
            ]

    class FakeDetector:
        def detect(self, _question, _history, _evidence):
            return EvidenceGap(True, "Employee count of Example Corp!")

    class FakeGenerator:
        def generate_answer(self, *_args, **_kwargs):
            return "It has 500 employees."

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        rewrite_enabled=True,
        rewrite_max_chars=256,
        multi_hop_enabled=True,
        max_hops=2,
        follow_up_max_chars=256,
    )
    retriever = FakeRetriever()
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
        evidence_gap_detector=FakeDetector(),
        query_rewriter=FakeRewriter(),
    )

    answer = pipeline.ask(
        "How many employees does it have?",
        history=[SimpleNamespace(role="assistant", content="Ada founded Example Corp.")],
    )

    assert retriever.calls == ["employee count of Example Corp"]
    assert answer.follow_up_query is None


def test_pipeline_returns_cached_answer_without_retrieval_or_generation():
    class FakeEmbedder:
        def embed_query(self, _query):
            return [1.0, 0.0, 0.0]

    class FailRetriever:
        def search_with_ids(self, *_args):
            raise AssertionError("cache hit must skip retrieval")

    class FailGenerator:
        def generate_answer(self, *_args, **_kwargs):
            raise AssertionError("cache hit must skip answer generation")

    class FakeCache:
        def corpus_version(self):
            return "version"

        def lookup(self, **_kwargs):
            return SimpleNamespace(
                text="Cached answer",
                sources=["/docs/cached.pdf"],
                chunk_ids=[12],
            )

        def store(self, **_kwargs):
            raise AssertionError("cache hits must not be stored again")

    settings = SimpleNamespace(
        top_k=6,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        chat_model="chat-model",
        multi_hop_enabled=False,
        max_hops=1,
    )
    pipeline = RAGPipeline(
        settings=settings,
        retriever=FailRetriever(),
        query_embedder=FakeEmbedder(),
        answer_generator=FailGenerator(),
        query_cache=FakeCache(),
    )

    answer = pipeline.ask("Question")

    assert answer.text == "Cached answer"
    assert answer.cached is True
    assert answer.telemetry["counters"]["cache_hit"] is True


def test_pipeline_reranks_broad_candidate_pool():
    class FakeEmbedder:
        def embed_query(self, _query):
            return [1.0, 0.0, 0.0]

    class FakeRetriever:
        def __init__(self):
            self.requested_top_k = 0

        def search_with_ids(self, _query, _embedding, top_k):
            self.requested_top_k = top_k
            return [
                ChunkSearchResult(1, "/docs/one.pdf", "one", 0.9),
                ChunkSearchResult(2, "/docs/two.pdf", "two", 0.8),
            ]

    class FakeGenerator:
        def generate_answer(self, *_args, **_kwargs):
            return "answer"

    class FakeReranker:
        def rerank(self, _query, results, top_k):
            return list(reversed(results))[:top_k]

    settings = SimpleNamespace(
        top_k=1,
        rerank_top_n=24,
        context_length=4096,
        max_output_tokens=512,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        multi_hop_enabled=False,
        max_hops=1,
    )
    retriever = FakeRetriever()
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        query_embedder=FakeEmbedder(),
        answer_generator=FakeGenerator(),
        reranker=FakeReranker(),
    )

    answer = pipeline.ask("Question")

    assert retriever.requested_top_k == 24
    assert answer.chunk_ids == [2]
    assert "rerank_ms" in answer.telemetry["stage_ms"]
