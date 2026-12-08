from pathlib import Path

import pytest

from duckdb_knowledge_base.config import Settings


@pytest.fixture(autouse=True)
def isolate_multi_hop_environment(monkeypatch):
    monkeypatch.setattr("duckdb_knowledge_base.config.load_dotenv", lambda: None)
    monkeypatch.setenv("RAG_MULTI_HOP_ENABLED", "false")
    monkeypatch.setenv("RAG_MAX_HOPS", "1")
    monkeypatch.setenv("RAG_FOLLOW_UP_MAX_CHARS", "256")
    monkeypatch.setenv("RAG_REWRITE_ENABLED", "false")
    monkeypatch.setenv("RAG_REWRITE_MAX_CHARS", "256")
    monkeypatch.setenv("RAG_REWRITE_MAX_TOKENS", "128")


def test_default_ingestion_folder(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_INGEST_DIR", raising=False)

    assert Settings.from_env().documents_path == Path("data/ingestion")


def test_ingest_dir_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_INGEST_DIR", "incoming")

    assert Settings.from_env().documents_path == Path("incoming")


def test_history_turns_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_HISTORY_TURNS", "7")

    assert Settings.from_env().history_turns == 7


def test_retrieval_and_chunking_overrides(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_TOP_K", "8")
    monkeypatch.setenv("RAG_TOP_K_OPTIONS", "4,8,10")
    monkeypatch.setenv("RAG_CHUNK_SIZE", "800")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "100")
    monkeypatch.setenv("RAG_EMBEDDING_BATCH_SIZE", "32")
    monkeypatch.setenv("RAG_RETRIEVAL_CANDIDATE_MULTIPLIER", "3")

    settings = Settings.from_env()

    assert settings.top_k == 8
    assert settings.top_k_options == (4, 8, 10)
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 100
    assert settings.embedding_batch_size == 32
    assert settings.retrieval_candidate_multiplier == 3


def test_multi_hop_settings_are_disabled_by_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_MULTI_HOP_ENABLED", raising=False)
    monkeypatch.delenv("RAG_MAX_HOPS", raising=False)
    monkeypatch.delenv("RAG_FOLLOW_UP_MAX_CHARS", raising=False)
    monkeypatch.delenv("RAG_REWRITE_ENABLED", raising=False)
    monkeypatch.delenv("RAG_REWRITE_MAX_CHARS", raising=False)
    monkeypatch.delenv("RAG_REWRITE_MAX_TOKENS", raising=False)

    settings = Settings.from_env()

    assert settings.multi_hop_enabled is False
    assert settings.max_hops == 1
    assert settings.follow_up_max_chars == 256
    assert settings.rewrite_enabled is False
    assert settings.rewrite_max_chars == 256
    assert settings.rewrite_max_tokens == 128


def test_multi_hop_settings_accept_valid_overrides(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_MULTI_HOP_ENABLED", "true")
    monkeypatch.setenv("RAG_MAX_HOPS", "2")
    monkeypatch.setenv("RAG_FOLLOW_UP_MAX_CHARS", "128")

    settings = Settings.from_env()

    assert settings.multi_hop_enabled is True
    assert settings.max_hops == 2
    assert settings.follow_up_max_chars == 128


def test_query_rewrite_settings_accept_valid_overrides(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_REWRITE_ENABLED", "true")
    monkeypatch.setenv("RAG_REWRITE_MAX_CHARS", "192")
    monkeypatch.setenv("RAG_REWRITE_MAX_TOKENS", "64")

    settings = Settings.from_env()

    assert settings.rewrite_enabled is True
    assert settings.rewrite_max_chars == 192
    assert settings.rewrite_max_tokens == 64


def test_extraction_settings_accept_ocr_table_and_vision_overrides(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_OCR_LANGUAGES", "en,fr")
    monkeypatch.setenv("RAG_TABLE_MODE", "fast")
    monkeypatch.setenv("OLLAMA_VISION_MODEL", "test-vision")

    settings = Settings.from_env()

    assert settings.ocr_languages == ("en", "fr")
    assert settings.table_mode == "fast"
    assert settings.vision_model == "test-vision"


def test_extraction_settings_reject_invalid_table_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_TABLE_MODE", "experimental")

    with pytest.raises(ValueError, match="RAG_TABLE_MODE"):
        Settings.from_env()
