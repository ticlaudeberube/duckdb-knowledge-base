from typing import Protocol


class ChunkRetriever(Protocol):
    def search_with_ids(
        self, query: str, query_embedding: list[float], top_k: int
    ) -> list["ChunkSearchResult"]: ...


class ChunkSearchResult(Protocol):
    chunk_id: int
    source: str
    content: str
    score: float


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class DocumentEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class AnswerGenerator(Protocol):
    def generate_answer(
        self,
        question: str,
        context: str,
        context_length: int,
        max_output_tokens: int,
    ) -> str: ...
