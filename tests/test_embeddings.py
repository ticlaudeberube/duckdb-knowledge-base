import pytest

from duckdb_knowledge_base.embeddings import format_embedding_input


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
