import logging
import tempfile
from collections.abc import Iterator
from pathlib import Path

import ollama
import pymupdf

from duckdb_knowledge_base.chunking import chunk_text
from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.embeddings import format_embedding_input
from duckdb_knowledge_base.protocols import ChunkWriter, DocumentEmbedder
from duckdb_knowledge_base.store import ChunkStore

LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".txt",
    ".md",
    ".docx",
}


class OllamaDocumentEmbedder:
    def __init__(
        self,
        host: str,
        model: str,
        dimensions: int,
        batch_size: int,
    ) -> None:
        self._client = ollama.Client(host=host)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embed(
                model=self._model,
                input=[format_embedding_input(text, self._model, "document") for text in batch],
            )
            batch_embeddings = response.embeddings
            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    f"Ollama returned {len(batch_embeddings)} embeddings for {len(batch)} chunks"
                )
            if any(len(embedding) != self._dimensions for embedding in batch_embeddings):
                raise ValueError(
                    f"Embedding model {self._model!r} did not return "
                    f"{self._dimensions}-dimensional vectors"
                )
            embeddings.extend(batch_embeddings)
        return embeddings


class NativeDocumentExtractor:
    def extract(self, filepath: Path) -> str:
        suffix = filepath.suffix.lower()
        if suffix in {".txt", ".md"}:
            return filepath.read_text(encoding="utf-8")
        if suffix == ".docx":
            return extract_docx_text(filepath)
        if suffix == ".pdf":
            return extract_pdf_text(filepath)
        return extract_image_text(filepath)


class DoclingDocumentExtractor:
    def __init__(self) -> None:
        from docling.document_converter import DocumentConverter

        self._converter = DocumentConverter()

    def extract(self, filepath: Path) -> str:
        result = self._converter.convert(str(filepath))
        return result.document.export_to_markdown()


class RoutedDocumentExtractor:
    def __init__(self) -> None:
        self._native = NativeDocumentExtractor()
        try:
            self._docling = DoclingDocumentExtractor()
        except (ImportError, OSError) as error:
            self._docling = None
            LOGGER.warning(
                "Docling is unavailable (%s); using PyMuPDF and native macOS Vision OCR "
                "where available.",
                error,
            )
        except Exception as error:  # noqa: BLE001 - third-party initialization varies
            self._docling = None
            LOGGER.warning(
                "Docling is unavailable (%s); using PyMuPDF and native macOS Vision OCR "
                "where available.",
                error,
            )

    def extract(self, filepath: Path) -> str:
        suffix = filepath.suffix.lower()
        if suffix in {".txt", ".md", ".docx"}:
            return self._native.extract(filepath)
        if self._docling is not None:
            try:
                return self._docling.extract(filepath)
            except Exception as error:  # noqa: BLE001 - fallback must cover Docling failures
                LOGGER.warning(
                    "Docling failed for %s (%s); attempting the native fallback",
                    filepath,
                    error,
                )
        return self._native.extract(filepath)


def extract_image_text(filepath: Path) -> str:
    try:
        from ocrmac import ocrmac
    except ImportError as error:
        raise RuntimeError(
            "Image OCR is unavailable. On macOS, run `uv sync`; otherwise use "
            "`docker compose run --rm rag ingest`."
        ) from error

    annotations = ocrmac.OCR(str(filepath), recognition_level="fast").recognize()
    return "\n".join(text.strip() for text, _, _ in annotations if text.strip())


def extract_pdf_text(filepath: Path) -> str:
    with pymupdf.open(filepath) as document:
        pages = []
        with tempfile.TemporaryDirectory() as temp_dir:
            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()
                if not text:
                    image_path = Path(temp_dir) / f"page-{page_number}.png"
                    page.get_pixmap(dpi=144).save(str(image_path))
                    text = extract_image_text(image_path)
                if text:
                    pages.append(f"## Page {page_number}\n{text}")
    markdown = "\n\n".join(pages)
    return markdown


def extract_docx_text(filepath: Path) -> str:
    try:
        from docx import Document
    except ImportError as error:
        raise RuntimeError(
            "DOCX ingestion is unavailable. Install the `python-docx` dependency."
        ) from error

    document = Document(str(filepath))
    paragraphs = [
        paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()
    ]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    return "\n\n".join(paragraphs)


def iter_documents(folder: Path) -> Iterator[Path]:
    if not folder.is_dir():
        raise NotADirectoryError(f"Documents directory does not exist: {folder}")
    yield from sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _embed_and_store_sources(
    sources: list[tuple[str, list[str]]],
    settings: Settings,
    ollama_client: ollama.Client,
    store: ChunkWriter,
    document_embedder: DocumentEmbedder | None = None,
) -> int:
    texts = [chunk for _, chunks in sources for chunk in chunks]
    if document_embedder is None:
        embeddings = []
        for start in range(0, len(texts), settings.embedding_batch_size):
            batch = texts[start : start + settings.embedding_batch_size]
            batch_embeddings = ollama_client.embed(
                model=settings.embedding_model,
                input=[
                    format_embedding_input(chunk, settings.embedding_model, "document")
                    for chunk in batch
                ],
            ).embeddings
            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    f"Ollama returned {len(batch_embeddings)} embeddings for {len(batch)} chunks"
                )
            if any(
                len(embedding) != settings.embedding_dimensions for embedding in batch_embeddings
            ):
                raise ValueError(
                    f"Embedding model {settings.embedding_model!r} did not return "
                    f"{settings.embedding_dimensions}-dimensional vectors"
                )
            embeddings.extend(batch_embeddings)
    else:
        embeddings = document_embedder.embed_documents(texts)
    offset = 0
    for source, chunks in sources:
        source_embeddings = embeddings[offset : offset + len(chunks)]
        with store.replace_source(source):
            store.insert_chunks(
                [
                    (source, chunk, embedding)
                    for chunk, embedding in zip(chunks, source_embeddings, strict=True)
                ]
            )
        offset += len(chunks)
    return len(texts)


def ingest_folder(
    folder: Path,
    settings: Settings,
    store: ChunkStore,
    *,
    document_embedder: DocumentEmbedder | None = None,
    document_extractor: "object | None" = None,
) -> int:
    if document_extractor is None:
        document_extractor = RoutedDocumentExtractor()
    ollama_client = ollama.Client(host=settings.ollama_host)
    indexed = 0
    pending_sources: list[tuple[str, list[str]]] = []
    pending_chunk_count = 0
    files = list(iter_documents(folder))
    retained_sources = {str(filepath.resolve()) for filepath in files}
    failed_count = 0

    def flush_pending() -> None:
        nonlocal indexed, pending_chunk_count
        if pending_sources:
            if document_embedder is None:
                if hasattr(settings, "embedding_model") and hasattr(
                    settings, "embedding_dimensions"
                ):
                    adapter = OllamaDocumentEmbedder(
                        settings.ollama_host,
                        settings.embedding_model,
                        settings.embedding_dimensions,
                        settings.embedding_batch_size,
                    )
                    indexed += _embed_and_store_sources(
                        pending_sources,
                        settings,
                        ollama_client,
                        store,
                        adapter,
                    )
                else:
                    indexed += _embed_and_store_sources(
                        pending_sources,
                        settings,
                        ollama_client,
                        store,
                    )
            else:
                indexed += _embed_and_store_sources(
                    pending_sources,
                    settings,
                    ollama_client,
                    store,
                    document_embedder,
                )
            pending_sources.clear()
            pending_chunk_count = 0

    store.drop_vector_index()
    try:
        for filepath in files:
            LOGGER.info("Parsing %s", filepath)
            source = str(filepath.resolve())
            try:
                markdown = document_extractor.extract(filepath)
            except Exception as error:
                failed_count += 1
                LOGGER.exception("Extraction failed for %s; retaining existing chunks", filepath)
                LOGGER.debug("Extraction error details: %s", error)
                continue
            if not markdown.strip():
                LOGGER.warning("No text found; removing stale chunks for %s", filepath)
                with store.replace_source(source):
                    pass
                continue
            chunks = [
                chunk
                for chunk in chunk_text(
                    markdown,
                    chunk_size=settings.chunk_size,
                    overlap=settings.chunk_overlap,
                )
                if chunk.strip()
            ]

            if (
                pending_sources
                and pending_chunk_count + len(chunks) > settings.embedding_batch_size
            ):
                flush_pending()
            if len(chunks) >= settings.embedding_batch_size:
                flush_pending()
                indexed += _embed_and_store_sources(
                    [(source, chunks)],
                    settings,
                    ollama_client,
                    store,
                    document_embedder,
                )
                continue
            pending_sources.append((source, chunks))
            pending_chunk_count += len(chunks)
            if pending_chunk_count >= settings.embedding_batch_size:
                flush_pending()
        flush_pending()
        store.reconcile_sources(retained_sources)
    finally:
        try:
            store.refresh_fts_index()
        finally:
            store.create_vector_index()
    LOGGER.info(
        "Indexed %d chunks from %s; %d files failed extraction",
        indexed,
        folder,
        failed_count,
    )
    return indexed
