from types import SimpleNamespace

import pytest

from duckdb_knowledge_base.reranking import FastEmbedReranker
from duckdb_knowledge_base.store import ChunkSearchResult


def _result(chunk_id: int, content: str) -> ChunkSearchResult:
    return ChunkSearchResult(chunk_id, f"/docs/{chunk_id}.txt", content, 1.0)


def test_reranker_orders_by_cross_encoder_scores(monkeypatch) -> None:
    encoder = SimpleNamespace(rerank=lambda _query, _documents: [-4.0, 2.0, 1.0])
    monkeypatch.setattr(
        "duckdb_knowledge_base.reranking._load_cross_encoder",
        lambda _model: encoder,
    )
    reranker = FastEmbedReranker("test-reranker")

    results = reranker.rerank(
        "question",
        [_result(1, "first"), _result(2, "second"), _result(3, "third")],
        top_k=2,
    )

    assert [result.chunk_id for result in results] == [2, 3]
    assert [result.score for result in results] == [2.0, 1.0]


def test_reranker_applies_threshold(monkeypatch) -> None:
    encoder = SimpleNamespace(rerank=lambda _query, _documents: [-3.0, 0.5])
    monkeypatch.setattr(
        "duckdb_knowledge_base.reranking._load_cross_encoder",
        lambda _model: encoder,
    )

    results = FastEmbedReranker("test-reranker", min_score=0.0).rerank(
        "question",
        [_result(1, "weak"), _result(2, "strong")],
        top_k=2,
    )

    assert [result.chunk_id for result in results] == [2]


def test_reranker_rejects_non_finite_scores(monkeypatch) -> None:
    encoder = SimpleNamespace(rerank=lambda _query, _documents: [float("nan")])
    monkeypatch.setattr(
        "duckdb_knowledge_base.reranking._load_cross_encoder",
        lambda _model: encoder,
    )

    with pytest.raises(RuntimeError, match="non-finite"):
        FastEmbedReranker("test-reranker").rerank("question", [_result(1, "passage")], 1)
