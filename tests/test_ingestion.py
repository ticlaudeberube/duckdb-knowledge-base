import builtins
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pymupdf
import pytest
from docx import Document

from duckdb_knowledge_base import ingestion
from duckdb_knowledge_base.ingestion import _embed_and_store_sources, extract_image_text
from duckdb_knowledge_base.store import ChunkStore
from duckdb_knowledge_base.telemetry import RunTelemetry


def test_ingestion_summary_format_status() -> None:
    summary = ingestion.IngestionSummary(
        5,
        added=2,
        updated=1,
        skipped=3,
        deleted=1,
        failed=0,
    )

    assert summary == 5
    assert summary.format_status() == "Added: 2 | Updated: 1 | Skipped: 3 | Deleted: 1"


def test_ingest_folder_preserves_existing_chunks_when_source_changes_during_embedding(tmp_path):
    document = tmp_path / "document.txt"
    document.write_text("Original text", encoding="utf-8")
    database_path = tmp_path / "rag.duckdb"
    source = str(document.resolve())

    class ChangingEmbedder:
        def embed_documents(self, texts):
            document.write_text("Changed concurrently", encoding="utf-8")
            return [[0.1, 0.2] for _ in texts]

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
        markdown_buffer_enabled=False,
        extract_backend="auto",
        agent_mode="heuristic",
        quality_gate_enabled=False,
        quality_gate_min_score=0.75,
    )

    with ChunkStore(
        database_path,
        embedding_dimensions=2,
        memory_limit="1GB",
        embedding_model="test",
    ) as store:
        with store.replace_source(source):
            store.insert_chunks([(source, "Existing passage", [1.0, 0.0])])
        store.record_indexed_document(
            source=source,
            sha256_hash="old",
            mtime_ns=1,
            file_size=13,
            chunk_count=1,
        )

        summary = ingestion.ingest_folder(
            tmp_path,
            settings,
            store,
            document_embedder=ChangingEmbedder(),
            document_extractor=ingestion.NativeDocumentExtractor(),
        )

        assert store.stats() == (1, 1)

    assert summary.failed == 1


def test_embed_and_store_sources_batches_chunks_across_files():
    class FakeClient:
        def __init__(self):
            self.inputs = []

        def embed(self, *, model, input):
            self.inputs.append(input)
            return SimpleNamespace(embeddings=[[0.1, 0.2] for _ in input])

    class FakeStore:
        def __init__(self):
            self.sources = []
            self.rows = []

        @contextmanager
        def replace_source(self, source):
            self.sources.append(source)
            yield

        def insert_chunks(self, rows):
            self.rows.extend(rows)

    client = FakeClient()
    store = FakeStore()
    settings = SimpleNamespace(
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
    )

    indexed = _embed_and_store_sources(
        [("first.pdf", ["first chunk"]), ("second.png", ["second chunk"])],
        settings,
        client,
        store,
    )

    assert indexed == 2
    assert len(client.inputs) == 1
    assert len(client.inputs[0]) == 2
    assert store.sources == ["first.pdf", "second.png"]
    assert [row[:2] for row in store.rows] == [
        ("first.pdf", "first chunk"),
        ("second.png", "second chunk"),
    ]


def test_embed_and_store_sources_accepts_injected_document_embedder():
    class FakeEmbedder:
        def embed_documents(self, texts):
            assert texts == ["first chunk", "second chunk"]
            return [[0.1, 0.2], [0.3, 0.4]]

    class FakeStore:
        def __init__(self):
            self.rows = []

        @contextmanager
        def replace_source(self, source):
            self.source = source
            yield

        def insert_chunks(self, rows):
            self.rows.extend(rows)

    store = FakeStore()
    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
    )

    indexed = _embed_and_store_sources(
        [("first.pdf", ["first chunk"]), ("second.png", ["second chunk"])],
        settings,
        object(),
        store,
        FakeEmbedder(),
    )

    assert indexed == 2
    assert [row[:2] for row in store.rows] == [
        ("first.pdf", "first chunk"),
        ("second.png", "second chunk"),
    ]


def test_ingest_folder_skips_unchanged_document(tmp_path):
    document = tmp_path / "document.txt"
    document.write_text("Unchanged content", encoding="utf-8")

    class FakeEmbedder:
        def __init__(self):
            self.calls = 0

        def embed_documents(self, texts):
            self.calls += 1
            return [[0.1, 0.2] for _ in texts]

    class FailIfExtracted:
        def extract(self, filepath):
            raise AssertionError(f"unchanged file was extracted: {filepath}")

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
        markdown_buffer_enabled=False,
        extract_backend="auto",
        agent_mode="heuristic",
        quality_gate_enabled=False,
        quality_gate_min_score=0.75,
    )
    embedder = FakeEmbedder()
    with ChunkStore(
        tmp_path / "rag.duckdb",
        embedding_dimensions=2,
        memory_limit="1GB",
        embedding_model="test",
    ) as store:
        first = ingestion.ingest_folder(
            tmp_path,
            settings,
            store,
            document_embedder=embedder,
            document_extractor=ingestion.NativeDocumentExtractor(),
        )
        telemetry = RunTelemetry()
        second = ingestion.ingest_folder(
            tmp_path,
            settings,
            store,
            document_embedder=embedder,
            document_extractor=FailIfExtracted(),
            telemetry=telemetry,
        )

    assert first == 1
    assert second == 0
    assert embedder.calls == 1
    assert telemetry.counters["unchanged_count"] == 1


def test_buffer_edit_reindexes_without_reextracting_source(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    document = documents / "document.txt"
    document.write_text("Source text", encoding="utf-8")
    buffer = tmp_path / "markdown" / "document.md"
    buffer.parent.mkdir()
    buffer.write_text("Original buffer text", encoding="utf-8")

    class FakeEmbedder:
        def __init__(self):
            self.calls = 0

        def embed_documents(self, texts):
            self.calls += 1
            return [[0.1, 0.2] for _ in texts]

    class FailIfExtracted:
        def extract(self, filepath):
            raise AssertionError(f"buffer-backed ingest extracted source: {filepath}")

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
        markdown_buffer_enabled=True,
        extract_backend="pymupdf",
        agent_mode="heuristic",
        quality_gate_enabled=False,
        quality_gate_min_score=0.75,
        ocr_languages=("fr-FR", "en-US"),
        table_mode="accurate",
        vision_model="vision-test",
    )
    embedder = FakeEmbedder()
    with ChunkStore(
        tmp_path / "rag.duckdb",
        embedding_dimensions=2,
        memory_limit="1GB",
        embedding_model="test",
    ) as store:
        store.record_extraction(
            source=str(document.resolve()),
            backend="pymupdf",
            md_path=str(buffer),
            source_sha256=ingestion.compute_file_sha256(document),
            source_mtime_ns=document.stat().st_mtime_ns,
            md_sha256=ingestion.compute_file_sha256(buffer),
            table_count=0,
            extraction_ms=0,
        )
        first = ingestion.ingest_folder(
            documents,
            settings,
            store,
            document_embedder=embedder,
            document_extractor=FailIfExtracted(),
        )
        buffer.write_text("Manually corrected buffer text", encoding="utf-8")
        telemetry = RunTelemetry()
        second = ingestion.ingest_folder(
            documents,
            settings,
            store,
            document_embedder=embedder,
            document_extractor=FailIfExtracted(),
            telemetry=telemetry,
        )

    assert first == 1
    assert second == 1
    assert embedder.calls == 2
    assert telemetry.counters["modified_count"] == 1


def test_ingest_folder_accepts_injected_document_extractor(monkeypatch, tmp_path):
    document = tmp_path / "document.pdf"
    document.touch()

    class FakeExtractor:
        def extract(self, filepath):
            assert filepath == document
            return "## Page 1\nInjected extraction"

    class FakeEmbedder:
        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

    class FakeStore:
        def __init__(self):
            self.rows = []

        def drop_vector_index(self):
            pass

        def refresh_fts_index(self):
            pass

        def create_vector_index(self):
            pass

        def reconcile_sources(self, _retained_sources):
            return 0

        @contextmanager
        def replace_source(self, _source):
            yield

        def insert_chunks(self, rows):
            self.rows.extend(rows)

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
    )
    store = FakeStore()

    monkeypatch.setattr(
        ingestion,
        "iter_documents",
        lambda _folder: iter([document]),
    )
    monkeypatch.setattr(ingestion.ollama, "Client", lambda **_kwargs: object())

    indexed = ingestion.ingest_folder(
        tmp_path,
        settings,
        store,
        document_embedder=FakeEmbedder(),
        document_extractor=FakeExtractor(),
    )

    assert indexed == 1
    assert len(store.rows) == 1


def test_ingest_folder_records_stage_telemetry(tmp_path):
    document = tmp_path / "document.txt"
    document.write_text("Telemetry content", encoding="utf-8")

    class FakeEmbedder:
        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

    class FakeStore:
        def __init__(self):
            self.rows = []

        def drop_vector_index(self):
            pass

        def refresh_fts_index(self):
            pass

        def create_vector_index(self):
            pass

        def reconcile_sources(self, _retained_sources):
            return 0

        @contextmanager
        def replace_source(self, _source):
            yield

        def insert_chunks(self, rows):
            self.rows.extend(rows)

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
    )
    telemetry = RunTelemetry()

    indexed = ingestion.ingest_folder(
        tmp_path,
        settings,
        FakeStore(),
        document_embedder=FakeEmbedder(),
        document_extractor=ingestion.NativeDocumentExtractor(),
        telemetry=telemetry,
    )

    assert indexed == 1
    assert set(telemetry.stage_ms) >= {"parse_ms", "chunk_ms", "embed_ms"}
    assert telemetry.counters["chunk_count"] == 1


def test_extract_image_text_uses_native_ocr(monkeypatch, tmp_path):
    class FakeOCR:
        def __init__(self, filepath, recognition_level, language_preference=None):
            assert filepath == str(image_path)
            assert recognition_level == "fast"
            assert language_preference == ["fr-FR", "en-US"]

        def recognize(self):
            return [
                ("  First line ", 0.99, []),
                ("", 0.1, []),
                ("Second line", 0.95, []),
            ]

    image_path = tmp_path / "screenshot.png"
    module = ModuleType("ocrmac")
    module.ocrmac = SimpleNamespace(OCR=FakeOCR)
    monkeypatch.setitem(sys.modules, "ocrmac", module)

    assert extract_image_text(image_path) == "First line\nSecond line"


def test_extract_image_text_uses_ollama_vision_fallback(monkeypatch, tmp_path):
    image_path = tmp_path / "diagram.png"
    image_path.write_bytes(b"fake-image")

    class FakeVisionClient:
        def __init__(self, *, host):
            assert host == "http://ollama.test"

        def chat(self, *, model, messages, options):
            assert model == "test-vision"
            assert messages[0]["images"] == [str(image_path)]
            assert options["temperature"] == 0.0
            return SimpleNamespace(message=SimpleNamespace(content="# Diagram\n- Alpha"))

    monkeypatch.setitem(sys.modules, "ocrmac", None)
    monkeypatch.setattr(ingestion.ollama, "Client", lambda **kwargs: FakeVisionClient(**kwargs))

    text = extract_image_text(
        image_path,
        host="http://ollama.test",
        vision_model="test-vision",
    )

    assert text == "# Diagram\n- Alpha"


def test_extract_pdf_text_reads_text_pages(tmp_path):
    pdf_path = tmp_path / "text.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "A text-based PDF")
        document.save(pdf_path)

    assert ingestion.extract_pdf_text(pdf_path) == "## Page 1\nA text-based PDF"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("notes.txt", "Plain text content"),
        ("readme.md", "# Heading\n\nMarkdown content"),
    ],
)
def test_native_text_extractors_read_utf8(tmp_path, filename, content):
    filepath = tmp_path / filename
    filepath.write_text(content, encoding="utf-8")

    assert ingestion.NativeDocumentExtractor().extract(filepath) == content


def test_docx_extractor_reads_paragraphs_and_tables(tmp_path):
    filepath = tmp_path / "document.docx"
    document = Document()
    document.add_heading("Document title", level=1)
    document.add_paragraph("Document paragraph")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Alpha"
    table.cell(1, 1).text = "Beta"
    document.save(filepath)

    text = ingestion.extract_docx_text(filepath)

    assert "Document title" in text
    assert "Document paragraph" in text
    assert "Name | Value" in text
    assert "Alpha | Beta" in text


def test_iter_documents_includes_text_markdown_and_docx(tmp_path):
    for filename in ("notes.txt", "readme.md", "guide.docx", "notes.rtf"):
        (tmp_path / filename).write_bytes(b"content")

    paths = list(ingestion.iter_documents(tmp_path))

    assert {path.name for path in paths} == {
        "notes.txt",
        "readme.md",
        "guide.docx",
    }


def test_ingest_folder_falls_back_when_docling_cannot_import(monkeypatch, tmp_path):
    document = tmp_path / "text.pdf"
    document.touch()
    parsed_files = []
    monkeypatch.setattr(ingestion, "iter_documents", lambda _folder: iter([document]))
    monkeypatch.setattr(
        ingestion,
        "PyMuPDF4LLMExtractor",
        lambda **_kwargs: SimpleNamespace(
            extract=lambda filepath: parsed_files.append(filepath) or "fallback text"
        ),
    )
    monkeypatch.setattr(ingestion.ollama, "Client", lambda **_kwargs: object())
    monkeypatch.setattr(
        ingestion,
        "_embed_and_store_sources",
        lambda sources, _settings, _client, _store, _embedder=None: sum(
            len(chunks) for _, chunks in sources
        ),
    )

    original_import = builtins.__import__

    def import_without_docling(name, *args, **kwargs):
        if name == "docling.document_converter":
            raise ModuleNotFoundError("Docling dependencies are unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_docling)

    class FakeStore:
        def drop_vector_index(self):
            pass

        def refresh_fts_index(self):
            pass

        def create_vector_index(self):
            pass

        def reconcile_sources(self, _retained_sources):
            return 0

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
    )
    assert ingestion.ingest_folder(tmp_path, settings, FakeStore()) == 1
    assert parsed_files == [document]


def test_ingest_folder_reconciles_removed_sources(monkeypatch, tmp_path):
    database_path = tmp_path / "rag.duckdb"
    removed_source = str((tmp_path / "removed.pdf").resolve())
    original_import = builtins.__import__
    with ChunkStore(database_path, embedding_dimensions=2, memory_limit="1GB") as store:
        with store.replace_source(removed_source):
            store.insert_chunks([(removed_source, "Stale passage", [1.0, 0.0])])

        monkeypatch.setattr(
            builtins,
            "__import__",
            lambda name, *args, **kwargs: (
                (_ for _ in ()).throw(ModuleNotFoundError("Docling unavailable"))
                if name == "docling.document_converter"
                else original_import(name, *args, **kwargs)
            ),
        )
        monkeypatch.setattr(ingestion.ollama, "Client", lambda **_kwargs: object())

        settings = SimpleNamespace(
            ollama_host="http://localhost:11434",
            embedding_batch_size=64,
            chunk_size=1000,
            chunk_overlap=150,
        )
        assert ingestion.ingest_folder(tmp_path, settings, store) == 0

        assert store.stats() == (0, 0)


def test_failed_extraction_retains_existing_source(monkeypatch, tmp_path):
    document = tmp_path / "document.pdf"
    document.touch()
    database_path = tmp_path / "rag.duckdb"
    source = str(document.resolve())
    original_import = builtins.__import__

    monkeypatch.setattr(
        builtins,
        "__import__",
        lambda name, *args, **kwargs: (
            (_ for _ in ()).throw(ModuleNotFoundError("Docling unavailable"))
            if name == "docling.document_converter"
            else original_import(name, *args, **kwargs)
        ),
    )
    monkeypatch.setattr(
        ingestion,
        "extract_pdf_text",
        lambda _filepath: (_ for _ in ()).throw(RuntimeError("malformed PDF")),
    )
    monkeypatch.setattr(ingestion.ollama, "Client", lambda **_kwargs: object())

    with ChunkStore(database_path, embedding_dimensions=2, memory_limit="1GB") as store:
        with store.replace_source(source):
            store.insert_chunks([(source, "Existing passage", [1.0, 0.0])])

        settings = SimpleNamespace(
            ollama_host="http://localhost:11434",
            embedding_batch_size=64,
            chunk_size=1000,
            chunk_overlap=150,
        )
        assert ingestion.ingest_folder(tmp_path, settings, store) == 0
        assert store.stats() == (1, 1)


def test_staged_ingestion_preserves_existing_chunks_when_embedding_fails(tmp_path):
    document = tmp_path / "document.txt"
    document.write_text("Replacement text", encoding="utf-8")
    database_path = tmp_path / "rag.duckdb"
    source = str(document.resolve())

    class FailingEmbedder:
        def embed_documents(self, _texts):
            raise RuntimeError("embedding unavailable")

    class TextExtractor:
        def extract(self, filepath):
            return filepath.read_text(encoding="utf-8")

    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=2,
        embedding_batch_size=64,
        chunk_size=1000,
        chunk_overlap=150,
    )

    with ChunkStore(
        database_path,
        embedding_dimensions=2,
        memory_limit="1GB",
        embedding_model="test",
    ) as store:
        with store.replace_source(source):
            store.insert_chunks([(source, "Existing passage", [1.0, 0.0])])

        with pytest.raises(RuntimeError, match="embedding unavailable"):
            ingestion.ingest_folder(
                tmp_path,
                settings,
                store,
                document_embedder=FailingEmbedder(),
                document_extractor=TextExtractor(),
            )

        assert store.stats() == (1, 1)
