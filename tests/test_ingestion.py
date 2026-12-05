import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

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
