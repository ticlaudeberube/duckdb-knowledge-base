"""Tests for the backend-aware extraction buffers."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from duckdb_knowledge_base.extraction import (
    ExtractionBackend,
    buffer_directory,
    clean_and_merge_markdown,
    count_markdown_tables,
    describe_backend,
    resolve_backend,
)
from duckdb_knowledge_base.ingestion import buffer_path_for, extract_documents
from duckdb_knowledge_base.store import ChunkStore


def test_backends_use_separate_buffer_directories(tmp_path: Path) -> None:
    root = tmp_path / "markdown"

    docling_dir = buffer_directory(root, ExtractionBackend.DOCLING)
    pymupdf_dir = buffer_directory(root, ExtractionBackend.PYMUPDF)

    assert docling_dir != pymupdf_dir
    assert docling_dir.name == "docling"
    assert pymupdf_dir.name == "pymupdf"


def test_resolve_backend_honours_an_explicit_pymupdf_request() -> None:
    assert resolve_backend("pymupdf") is ExtractionBackend.PYMUPDF


def test_resolve_backend_rejects_docling_when_it_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "duckdb_knowledge_base.extraction.docling_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError, match="Docling"):
        resolve_backend("docling")


def test_resolve_backend_auto_falls_back_to_pymupdf(monkeypatch) -> None:
    monkeypatch.setattr(
        "duckdb_knowledge_base.extraction.docling_available",
        lambda: False,
    )

    assert resolve_backend("auto") is ExtractionBackend.PYMUPDF


def test_describe_backend_names_the_running_platform() -> None:
    assert "Docling" in describe_backend(ExtractionBackend.DOCLING)
    assert "PyMuPDF" in describe_backend(ExtractionBackend.PYMUPDF)


def test_buffer_paths_for_same_named_files_do_not_collide(tmp_path: Path) -> None:
    first = tmp_path / "a" / "report.pdf"
    second = tmp_path / "b" / "report.pdf"

    first_buffer = buffer_path_for(tmp_path, ExtractionBackend.PYMUPDF, first)
    second_buffer = buffer_path_for(tmp_path, ExtractionBackend.PYMUPDF, second)

    assert first_buffer != second_buffer
    assert first_buffer.suffix == ".md"


def test_clean_and_merge_markdown_normalizes_non_breaking_spaces() -> None:
    assert clean_and_merge_markdown("a\xa0b") == "a b"


def test_clean_and_merge_markdown_strips_running_footers() -> None:
    text = (
        "Body text.\n"
        "These materials are © 2024 John Wiley & Sons, Inc. "
        "Any dissemination is strictly prohibited.\n"
        "CHAPTER 1 Understanding Data Intelligence 3\n"
        "More body.\n"
    )
    cleaned = clean_and_merge_markdown(text)
    assert "These materials" not in cleaned
    assert "CHAPTER 1" not in cleaned
    assert "Body text." in cleaned


def test_clean_and_merge_markdown_renumbers_identical_page_markers() -> None:
    text = "## Page 1\nAlpha.\n## Page 1\nBeta.\n## Page 1\nGamma.\n"
    cleaned = clean_and_merge_markdown(text)
    assert "## Page 1" in cleaned
    assert "## Page 2" in cleaned
    assert "## Page 3" in cleaned


def test_clean_and_merge_markdown_dehyphenates_broken_words() -> None:
    assert "revolutionizing" in clean_and_merge_markdown("revolu- tionizing")
    assert "organization" in clean_and_merge_markdown("organ\u00adization")
    assert "end-to-end" in clean_and_merge_markdown("an end-to-end platform")


def test_clean_and_merge_markdown_unwraps_inline_markup() -> None:
    cleaned = clean_and_merge_markdown("- **»**<sup>The value of AI</sup> and ~~old~~ text")
    assert "<sup>" not in cleaned
    assert "»" not in cleaned
    assert "The value of AI" in cleaned
    assert "old" in cleaned


def test_clean_and_merge_markdown_normalizes_headings() -> None:
    cleaned = clean_and_merge_markdown("###### **<u>Table of Contents</u>**\nBody.\n")
    assert "#### Table of Contents" in cleaned


def test_clean_and_merge_markdown_strips_toc_dot_leaders() -> None:
    cleaned = clean_and_merge_markdown("|About This Book ............ 1|\n")
    assert "...." not in cleaned
    assert "About This Book" in cleaned


def test_clean_and_merge_markdown_is_idempotent() -> None:
    text = "## Page 1\nRevolu- tionizing <sup>AI</sup>.\nThese materials are © 2024 Wiley. Any dissemination is strictly prohibited.\n"
    once = clean_and_merge_markdown(text)
    assert clean_and_merge_markdown(once) == once


def test_clean_and_merge_markdown_merges_a_table_split_across_pages() -> None:
    text = (
        "| Name | Value |\n"
        "| --- | --- |\n"
        "| alpha | 1 |\n"
        "| --- | --- |\n"
        "| Name | Value |\n"
        "| beta | 2 |\n"
    )

    merged = clean_and_merge_markdown(text)

    # The repeated header and its separator are dropped, and the body rows
    # stay in one table.
    assert merged.count("| Name | Value |") == 1
    assert "| alpha | 1 |" in merged
    assert "| beta | 2 |" in merged


def test_count_markdown_tables_requires_a_separator_row() -> None:
    mangled = "| Country\n| Region\n| Population\n"
    wellformed = "| Country | Region |\n| --- | --- |\n| A | B |\n"

    assert count_markdown_tables(mangled) == 0
    assert count_markdown_tables(wellformed) == 1


def test_extraction_records_the_backend_and_skips_unchanged_sources(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "note.pdf"
    source.write_bytes(b"%PDF-1.4 fake")

    calls: list[Path] = []

    class CountingExtractor:
        def extract(self, filepath: Path) -> str:
            calls.append(filepath)
            return "## Page 1\nExtracted content"

    settings = SimpleNamespace(
        markdown_dir=tmp_path / "markdown",
        extract_backend="pymupdf",
    )

    with ChunkStore(tmp_path / "rag.duckdb", embedding_dimensions=3, memory_limit="1GB") as store:
        extracted, skipped, failed = extract_documents(
            documents,
            settings,
            store,
            document_extractor=CountingExtractor(),
            backend=ExtractionBackend.PYMUPDF,
        )

        assert (extracted, skipped, failed) == (1, 0, 0)
        assert len(calls) == 1

        record = store.get_extraction(str(source.resolve()), "pymupdf")
        assert record is not None
        assert record[1] == "pymupdf"
        assert Path(str(record[2])).exists()

        # A second run over an unchanged source performs no extraction.
        extracted, skipped, failed = extract_documents(
            documents,
            settings,
            store,
            document_extractor=CountingExtractor(),
            backend=ExtractionBackend.PYMUPDF,
        )

        assert (extracted, skipped, failed) == (0, 1, 0)
        assert len(calls) == 1


def test_extraction_keeps_one_buffer_per_backend(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "note.pdf"
    source.write_bytes(b"%PDF-1.4 fake")

    class TextExtractor:
        def extract(self, filepath: Path) -> str:
            return "Extracted content"

    settings = SimpleNamespace(
        markdown_dir=tmp_path / "markdown",
        extract_backend="auto",
    )

    with ChunkStore(tmp_path / "rag.duckdb", embedding_dimensions=3, memory_limit="1GB") as store:
        for backend in (ExtractionBackend.DOCLING, ExtractionBackend.PYMUPDF):
            extract_documents(
                documents,
                settings,
                store,
                document_extractor=TextExtractor(),
                backend=backend,
            )

        docling = store.get_extraction(str(source.resolve()), "docling")
        pymupdf = store.get_extraction(str(source.resolve()), "pymupdf")

        assert docling is not None
        assert pymupdf is not None
        # The two backends keep separate buffer files.
        assert docling[2] != pymupdf[2]
        assert len(store.list_extractions()) == 2


def test_deleting_a_source_purges_its_buffer(tmp_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "note.pdf"
    source.write_bytes(b"%PDF-1.4 fake")

    class TextExtractor:
        def extract(self, filepath: Path) -> str:
            return "Extracted content"

    settings = SimpleNamespace(
        markdown_dir=tmp_path / "markdown",
        extract_backend="auto",
    )

    with ChunkStore(tmp_path / "rag.duckdb", embedding_dimensions=3, memory_limit="1GB") as store:
        extract_documents(
            documents,
            settings,
            store,
            document_extractor=TextExtractor(),
            backend=ExtractionBackend.PYMUPDF,
        )
        record = store.get_extraction(str(source.resolve()), "pymupdf")
        assert record is not None
        buffer_file = Path(str(record[2]))
        assert buffer_file.exists()

        source.unlink()
        extract_documents(
            documents,
            settings,
            store,
            document_extractor=TextExtractor(),
            backend=ExtractionBackend.PYMUPDF,
        )

        assert store.get_extraction(str(source.resolve()), "pymupdf") is None
        assert not buffer_file.exists()
