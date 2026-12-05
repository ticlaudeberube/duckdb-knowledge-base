from pathlib import Path

from duckdb_knowledge_base.config import Settings


def test_default_ingestion_folder(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_INGEST_DIR", raising=False)

    assert Settings.from_env().documents_path == Path("data/ingestion")


def test_ingest_dir_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_INGEST_DIR", "incoming")

    assert Settings.from_env().documents_path == Path("incoming")
