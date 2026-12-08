from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class ChatHistoryMessage(Protocol):
    role: str
    content: str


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


class QueryRewriter(Protocol):
    def rewrite(self, question: str, history: Sequence[ChatHistoryMessage]) -> str | None: ...


class DocumentEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class ChunkWriter(Protocol):
    def replace_source(self, source: str): ...

    def insert_chunks(self, rows: list[tuple[str, str, list[float]]]) -> None: ...

    def reconcile_sources(self, retained_sources: set[str]) -> int: ...

    def drop_vector_index(self) -> None: ...

    def refresh_fts_index(self) -> None: ...

    def create_vector_index(self) -> None: ...

    def replace_folder(
        self,
        replacements: list[tuple[str, list[tuple[str, list[float]]]]],
        retained_sources: set[str],
        document_metadata: dict[str, dict[str, object]] | None = None,
    ) -> int: ...


class DocumentExtractor(Protocol):
    def extract(self, filepath: Path) -> str: ...


class AnswerGenerator(Protocol):
    def generate_answer(
        self,
        question: str,
        context: str,
        context_length: int,
        max_output_tokens: int,
        history: Sequence[ChatHistoryMessage] | None = None,
    ) -> str: ...


class EvidenceGapDetector(Protocol):
    def detect(
        self,
        question: str,
        history: Sequence[ChatHistoryMessage] | None,
        evidence: str,
    ) -> dict[str, object] | None: ...
