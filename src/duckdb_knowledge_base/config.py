import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

MEMORY_LIMIT_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)",
    re.IGNORECASE,
)


def _positive_int_from_env(name: str, default: str) -> int:
    try:
        value = int(os.getenv(name, default))
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Settings:
    database_path: Path
    documents_path: Path
    embedding_model: str
    chat_model: str
    embedding_dimensions: int
    memory_limit: str
    ollama_host: str
    context_length: int
    max_output_tokens: int

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        dimensions = _positive_int_from_env("EMBEDDING_DIMENSIONS", "768")
        context_length = _positive_int_from_env("OLLAMA_NUM_CTX", "4096")
        max_output_tokens = _positive_int_from_env("OLLAMA_NUM_PREDICT", "512")

        memory_limit = os.getenv("DUCKDB_MEMORY_LIMIT", "4GB")
        if not MEMORY_LIMIT_PATTERN.fullmatch(memory_limit):
            raise ValueError(
                "DUCKDB_MEMORY_LIMIT must be a number followed by a byte unit, "
                "such as 4GB or 512MiB"
            )

        return cls(
            database_path=Path(os.getenv("RAG_DB_PATH", "rag.duckdb")),
            documents_path=Path(os.getenv("RAG_INGEST_DIR", "data/ingestion")),
            embedding_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b"),
            embedding_dimensions=dimensions,
            memory_limit=memory_limit,
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            context_length=context_length,
            max_output_tokens=max_output_tokens,
        )
