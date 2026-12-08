import math
from collections.abc import Sequence
from functools import lru_cache

from duckdb_knowledge_base.store import ChunkSearchResult


@lru_cache(maxsize=1)
def _load_cross_encoder(model_name: str):
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as error:
        raise RuntimeError(
            "Reranking requires the optional 'rerank' dependency. "
            "Install it with `uv sync --extra rerank`."
        ) from error
    return TextCrossEncoder(model_name=model_name)


class FastEmbedReranker:
    """Score query-passage pairs with one lazily loaded ONNX cross-encoder."""

    def __init__(self, model_name: str, min_score: float | None = None) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        self._model_name = model_name
        self._min_score = min_score

    def rerank(
        self,
        query: str,
        results: Sequence[ChunkSearchResult],
        top_k: int,
    ) -> list[ChunkSearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not results:
            return []
        scores = list(
            _load_cross_encoder(self._model_name).rerank(
                query,
                [result.content for result in results],
            )
        )
        if len(scores) != len(results):
            raise RuntimeError(
                f"Reranker returned {len(scores)} scores for {len(results)} passages"
            )
        ranked: list[ChunkSearchResult] = []
        for result, raw_score in zip(results, scores, strict=True):
            score = float(raw_score)
            if not math.isfinite(score):
                raise RuntimeError("Reranker returned a non-finite score")
            if self._min_score is None or score >= self._min_score:
                ranked.append(
                    ChunkSearchResult(
                        chunk_id=result.chunk_id,
                        source=result.source,
                        content=result.content,
                        score=score,
                    )
                )
        ranked.sort(key=lambda result: result.score, reverse=True)
        return ranked[:top_k]
