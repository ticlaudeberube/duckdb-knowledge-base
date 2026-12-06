import pytest

from duckdb_knowledge_base.chunking import chunk_text


def test_chunk_text_applies_overlap() -> None:
    assert chunk_text("abcdefgh", chunk_size=5, overlap=2) == ["abcde", "defgh"]


def test_chunk_text_handles_empty_input() -> None:
    assert chunk_text("", chunk_size=1000, overlap=150) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (5, -1), (5, 5)],
)
def test_chunk_text_rejects_invalid_sizes(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size, overlap)
