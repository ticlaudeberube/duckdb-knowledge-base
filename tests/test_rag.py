from types import SimpleNamespace

import ollama
import pytest

from duckdb_knowledge_base.rag import Answer, ask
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
