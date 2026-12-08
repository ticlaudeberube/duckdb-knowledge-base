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


def _nonnegative_int_from_env(name: str, default: str) -> int:
    try:
        value = int(os.getenv(name, default))
    except ValueError as error:
        raise ValueError(f"{name} must be a non-negative integer") from error
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _int_list_from_env(name: str, default: str) -> tuple[int, ...]:
    raw = os.getenv(name, default)
    try:
        values = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as error:
        raise ValueError(f"{name} must contain comma-separated positive integers") from error
    if not values or any(value < 1 for value in values):
        raise ValueError(f"{name} must contain comma-separated positive integers")
    return tuple(dict.fromkeys(values))


def _bool_from_env(name: str, default: str) -> bool:
    value = os.getenv(name, default).strip().lower()
    if value not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValueError(f"{name} must be true or false")
    return value in {"true", "1", "yes"}


def _enum_from_env(name: str, default: str, allowed: tuple[str, ...]) -> str:
    """Read an enumerated setting and reject unknown values at startup.

    An unknown mode is a configuration mistake, so it fails loudly instead of
    silently falling back to a default the operator did not ask for.
    """
    value = os.getenv(name, default).strip().lower()
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}")
    return value


def _float_from_env(name: str, default: str) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error


def _optional_float_from_env(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error


def _string_list_from_env(name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(name, default)
    values = tuple(dict.fromkeys(value.strip() for value in raw.split(",") if value.strip()))
    if not values:
        raise ValueError(f"{name} must contain at least one value")
    return values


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
    history_turns: int
    top_k: int
    top_k_options: tuple[int, ...]
    chunk_size: int
    chunk_overlap: int
    embedding_batch_size: int
    retrieval_candidate_multiplier: int
    rrf_min_score: float
    prompt_min_chars: int
    prompt_chars_per_token: int
    rewrite_enabled: bool
    rewrite_max_chars: int
    rewrite_max_tokens: int
    multi_hop_enabled: bool
    max_hops: int
    follow_up_max_chars: int
    markdown_dir: Path
    markdown_buffer_enabled: bool
    extract_backend: str
    agent_mode: str
    quality_gate_min_score: float
    quality_gate_enabled: bool
    ocr_languages: tuple[str, ...]
    table_mode: str
    vision_model: str
    metadata_filter_enabled: bool
    default_min_query_quality: float
    cache_enabled: bool
    cache_similarity_threshold: float
    cache_max_entries: int
    rerank_enabled: bool
    rerank_model: str
    rerank_top_n: int
    rerank_min_score: float | None

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        dimensions = _positive_int_from_env("EMBEDDING_DIMENSIONS", "768")
        context_length = _positive_int_from_env("OLLAMA_NUM_CTX", "4096")
        max_output_tokens = _positive_int_from_env("OLLAMA_NUM_PREDICT", "512")
        history_turns = _positive_int_from_env("RAG_HISTORY_TURNS", "4")
        top_k = _positive_int_from_env("RAG_TOP_K", "6")
        top_k_options = _int_list_from_env("RAG_TOP_K_OPTIONS", "3,4,5,6,8,10")
        chunk_size = _positive_int_from_env("RAG_CHUNK_SIZE", "1000")
        chunk_overlap = _nonnegative_int_from_env("RAG_CHUNK_OVERLAP", "150")
        if chunk_overlap >= chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        embedding_batch_size = _positive_int_from_env("RAG_EMBEDDING_BATCH_SIZE", "64")
        retrieval_candidate_multiplier = _positive_int_from_env(
            "RAG_RETRIEVAL_CANDIDATE_MULTIPLIER",
            "4",
        )
        rrf_min_score = _float_from_env("RAG_RRF_MIN_SCORE", "0")
        if rrf_min_score < 0.0:
            raise ValueError("RAG_RRF_MIN_SCORE must be non-negative")
        prompt_min_chars = _positive_int_from_env("RAG_PROMPT_MIN_CHARS", "512")
        prompt_chars_per_token = _positive_int_from_env("RAG_PROMPT_CHARS_PER_TOKEN", "4")
        rewrite_enabled = _bool_from_env("RAG_REWRITE_ENABLED", "false")
        rewrite_max_chars = _positive_int_from_env("RAG_REWRITE_MAX_CHARS", "256")
        rewrite_max_tokens = _positive_int_from_env("RAG_REWRITE_MAX_TOKENS", "128")
        multi_hop_enabled = _bool_from_env("RAG_MULTI_HOP_ENABLED", "false")
        max_hops = _positive_int_from_env("RAG_MAX_HOPS", "1")
        if max_hops > 2:
            raise ValueError("RAG_MAX_HOPS must be 1 or 2")
        follow_up_max_chars = _positive_int_from_env("RAG_FOLLOW_UP_MAX_CHARS", "256")
        markdown_buffer_enabled = _bool_from_env("RAG_MARKDOWN_BUFFER_ENABLED", "false")
        extract_backend = _enum_from_env(
            "RAG_EXTRACT_BACKEND",
            "auto",
            ("auto", "docling", "pymupdf"),
        )
        agent_mode = _enum_from_env(
            "RAG_AGENT_MODE",
            "heuristic",
            ("heuristic", "llm"),
        )
        quality_gate_min_score = _float_from_env("RAG_QUALITY_GATE_MIN_SCORE", "0.75")
        if not 0.0 <= quality_gate_min_score <= 1.0:
            raise ValueError("RAG_QUALITY_GATE_MIN_SCORE must be between 0.0 and 1.0")
        quality_gate_enabled = _bool_from_env("RAG_QUALITY_GATE_ENABLED", "false")
        ocr_languages = _string_list_from_env("RAG_OCR_LANGUAGES", "fr-FR,en-US")
        table_mode = _enum_from_env(
            "RAG_TABLE_MODE",
            "accurate",
            ("fast", "accurate"),
        )
        vision_model = os.getenv("OLLAMA_VISION_MODEL", "qwen3-vl:2b").strip()
        if not vision_model:
            raise ValueError("OLLAMA_VISION_MODEL must not be empty")
        metadata_filter_enabled = _bool_from_env("RAG_METADATA_FILTER_ENABLED", "false")
        default_min_query_quality = _float_from_env("RAG_DEFAULT_MIN_QUERY_QUALITY", "0")
        if not 0.0 <= default_min_query_quality <= 1.0:
            raise ValueError("RAG_DEFAULT_MIN_QUERY_QUALITY must be between 0.0 and 1.0")
        cache_enabled = _bool_from_env("RAG_CACHE_ENABLED", "false")
        cache_similarity_threshold = _float_from_env(
            "RAG_CACHE_SIMILARITY_THRESHOLD",
            "0.96",
        )
        if not 0.0 <= cache_similarity_threshold <= 1.0:
            raise ValueError("RAG_CACHE_SIMILARITY_THRESHOLD must be between 0.0 and 1.0")
        cache_max_entries = _positive_int_from_env("RAG_CACHE_MAX_ENTRIES", "500")
        rerank_enabled = _bool_from_env("RAG_RERANK_ENABLED", "false")
        rerank_model = os.getenv(
            "RAG_RERANK_MODEL",
            "Xenova/ms-marco-MiniLM-L-6-v2",
        ).strip()
        if not rerank_model:
            raise ValueError("RAG_RERANK_MODEL must not be empty")
        rerank_top_n = _positive_int_from_env("RAG_RERANK_TOP_N", "24")
        rerank_min_score = _optional_float_from_env("RAG_RERANK_MIN_SCORE")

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
            history_turns=history_turns,
            top_k=top_k,
            top_k_options=top_k_options,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_batch_size=embedding_batch_size,
            retrieval_candidate_multiplier=retrieval_candidate_multiplier,
            rrf_min_score=rrf_min_score,
            prompt_min_chars=prompt_min_chars,
            prompt_chars_per_token=prompt_chars_per_token,
            rewrite_enabled=rewrite_enabled,
            rewrite_max_chars=rewrite_max_chars,
            rewrite_max_tokens=rewrite_max_tokens,
            multi_hop_enabled=multi_hop_enabled,
            max_hops=max_hops,
            follow_up_max_chars=follow_up_max_chars,
            markdown_dir=Path(os.getenv("RAG_MARKDOWN_DIR", "data/markdown")),
            markdown_buffer_enabled=markdown_buffer_enabled,
            extract_backend=extract_backend,
            agent_mode=agent_mode,
            quality_gate_min_score=quality_gate_min_score,
            quality_gate_enabled=quality_gate_enabled,
            ocr_languages=ocr_languages,
            table_mode=table_mode,
            vision_model=vision_model,
            metadata_filter_enabled=metadata_filter_enabled,
            default_min_query_quality=default_min_query_quality,
            cache_enabled=cache_enabled,
            cache_similarity_threshold=cache_similarity_threshold,
            cache_max_entries=cache_max_entries,
            rerank_enabled=rerank_enabled,
            rerank_model=rerank_model,
            rerank_top_n=rerank_top_n,
            rerank_min_score=rerank_min_score,
        )
