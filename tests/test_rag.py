from types import SimpleNamespace

import ollama
import pytest

from duckdb_knowledge_base.rag import Answer, EvidenceGap, RAGPipeline, ask
from duckdb_knowledge_base.store import ChunkSearchResult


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

    monkeypatch.setattr("duckdb_knowledge_base.rag.ollama.Client", lambda **_kwargs: FakeClient())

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

    monkeypatch.setattr("duckdb_knowledge_base.rag.ollama.Client", lambda **_kwargs: FakeClient())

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

    monkeypatch.setattr("duckdb_knowledge_base.rag.ollama.Client", lambda **_kwargs: FakeClient())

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
