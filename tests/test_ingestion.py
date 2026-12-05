import builtins
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pymupdf

from duckdb_knowledge_base import ingestion
from duckdb_knowledge_base.ingestion import _embed_and_store_sources, extract_image_text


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
    settings = SimpleNamespace(embedding_model="test", embedding_dimensions=2)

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


def test_extract_image_text_uses_native_ocr(monkeypatch, tmp_path):
    class FakeOCR:
        def __init__(self, filepath, recognition_level):
            assert filepath == str(image_path)
            assert recognition_level == "fast"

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


def test_extract_pdf_text_reads_text_pages(tmp_path):
    pdf_path = tmp_path / "text.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "A text-based PDF")
        document.save(pdf_path)

    assert ingestion.extract_pdf_text(pdf_path) == "## Page 1\nA text-based PDF"


def test_ingest_folder_falls_back_when_docling_cannot_import(monkeypatch, tmp_path):
    document = tmp_path / "text.pdf"
    document.touch()
    parsed_files = []
    monkeypatch.setattr(ingestion, "iter_documents", lambda _folder: iter([document]))
    monkeypatch.setattr(
        ingestion,
        "extract_pdf_text",
        lambda filepath: parsed_files.append(filepath) or "fallback text",
    )
    monkeypatch.setattr(ingestion.ollama, "Client", lambda **_kwargs: object())
    monkeypatch.setattr(
        ingestion,
        "_embed_and_store_sources",
        lambda sources, _settings, _client, _store: sum(len(chunks) for _, chunks in sources),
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

    settings = SimpleNamespace(ollama_host="http://localhost:11434")
    assert ingestion.ingest_folder(tmp_path, settings, FakeStore()) == 1
    assert parsed_files == [document]
