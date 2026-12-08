from types import SimpleNamespace

import pytest

from duckdb_knowledge_base.embeddings import format_embedding_input, validate_embedding_vector
from duckdb_knowledge_base.ingestion import OllamaDocumentEmbedder
from duckdb_knowledge_base.providers import OllamaQueryEmbedder


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("query", "search_query: local RAG"),
        ("document", "search_document: local RAG"),
    ],
)
def test_nomic_embedding_input_uses_task_prefix(task: str, expected: str) -> None:
    assert format_embedding_input("local RAG", "nomic-embed-text", task) == expected


def test_other_embedding_models_receive_unmodified_text() -> None:
    assert format_embedding_input("local RAG", "bge-m3", "query") == "local RAG"


def test_document_embedder_empty_input_makes_no_provider_call() -> None:
    class FakeClient:
        def embed(self, **_kwargs):
            raise AssertionError("empty input must not call Ollama")

    embedder = OllamaDocumentEmbedder(
        host="http://localhost:11434",
        model="nomic-test",
        dimensions=3,
        batch_size=64,
        client=FakeClient(),
    )

    assert embedder.embed_documents([]) == []


@pytest.mark.parametrize(
    ("text_count", "batch_size", "expected_batch_sizes"),
    [
        (64, 64, [64]),
        (65, 64, [64, 1]),
    ],
)
def test_document_embedder_batch_boundaries(
    text_count: int,
    batch_size: int,
    expected_batch_sizes: list[int],
) -> None:
    batch_sizes: list[int] = []

    class FakeClient:
        def embed(self, *, model, input):
            assert model == "nomic-test"
            batch_sizes.append(len(input))
            return SimpleNamespace(embeddings=[[1.0, 0.0, 0.0] for _ in input])

    embedder = OllamaDocumentEmbedder(
        host="http://localhost:11434",
        model="nomic-test",
        dimensions=3,
        batch_size=batch_size,
        client=FakeClient(),
    )
    vectors = embedder.embed_documents([f"text-{index}" for index in range(text_count)])

    assert len(vectors) == text_count
    assert batch_sizes == expected_batch_sizes


def test_document_embedder_rejects_count_mismatch() -> None:
    class FakeClient:
        def embed(self, *, model, input):
            return SimpleNamespace(embeddings=[[1.0, 0.0, 0.0]])

    embedder = OllamaDocumentEmbedder(
        host="http://localhost:11434",
        model="nomic-test",
        dimensions=3,
        batch_size=64,
        client=FakeClient(),
    )

    with pytest.raises(RuntimeError, match="returned 1 embeddings for 2 chunks"):
        embedder.embed_documents(["first", "second"])


def test_document_embedder_rejects_wrong_dimension() -> None:
    class FakeClient:
        def embed(self, *, model, input):
            return SimpleNamespace(embeddings=[[1.0, 0.0] for _ in input])

    embedder = OllamaDocumentEmbedder(
        host="http://localhost:11434",
        model="nomic-test",
        dimensions=3,
        batch_size=64,
        client=FakeClient(),
    )

    with pytest.raises(ValueError, match="2 dimensions"):
        embedder.embed_documents(["text"])


def test_embedding_vector_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding_vector(
            [1.0, float("nan"), 0.0],
            model="nomic-test",
            dimensions=3,
        )


def test_document_embedder_rejects_non_positive_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        OllamaDocumentEmbedder(
            host="http://localhost:11434",
            model="nomic-test",
            dimensions=3,
            batch_size=0,
        )


def test_query_embedder_requires_exactly_one_valid_embedding() -> None:
    class FakeClient:
        def embed(self, *, model, input):
            assert input == "search_query: question"
            return SimpleNamespace(embeddings=[[1.0, 0.0, 0.0]])

    embedder = OllamaQueryEmbedder(
        host="http://localhost:11434",
        model="nomic-embed-text",
        dimensions=3,
        client=FakeClient(),
    )

    assert embedder.embed_query("question") == [1.0, 0.0, 0.0]
