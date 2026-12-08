import hashlib
import logging
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import ollama
import pymupdf

from duckdb_knowledge_base.agent_profiler import DocumentProfiler, HeuristicProfiler
from duckdb_knowledge_base.chunking import chunk_text
from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.embeddings import format_embedding_input, validate_embedding_vector
from duckdb_knowledge_base.extraction import (
    ExtractionBackend,
    buffer_directory,
    clean_and_merge_markdown,
    compute_file_sha256,
    compute_sha256,
    count_markdown_tables,
    resolve_backend,
    resolve_backend_leniently,
)
from duckdb_knowledge_base.protocols import ChunkWriter, DocumentEmbedder
from duckdb_knowledge_base.quality import compute_markdown_quality
from duckdb_knowledge_base.store import ChunkStore
from duckdb_knowledge_base.telemetry import RunTelemetry

LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".txt",
    ".md",
    ".docx",
}

#: Extensions whose content is produced by a PDF/image extraction backend.
#: These are the documents that benefit from the reviewable Markdown buffer.
BUFFERABLE_EXTENSIONS = {".pdf", ".png", ".jpg"}


class IngestionSummary(int):
    """Integer-compatible ingestion result with source classification counts."""

    def __new__(
        cls,
        chunk_count: int = 0,
        *,
        added: int = 0,
        updated: int = 0,
        skipped: int = 0,
        deleted: int = 0,
        failed: int = 0,
    ) -> Self:
        instance = super().__new__(cls, chunk_count)
        instance.added = added
        instance.updated = updated
        instance.skipped = skipped
        instance.deleted = deleted
        instance.failed = failed
        return instance

    def format_status(self) -> str:
        return (
            f"Added: {self.added} | Updated: {self.updated} | "
            f"Skipped: {self.skipped} | Deleted: {self.deleted}"
        )


class OllamaDocumentEmbedder:
    """The single Ollama document-embedding adapter.

    Every ingestion path routes through this class. It applies the Nomic task
    prefix, batches requests, and validates the returned count and dimensions
    at the boundary, so a provider that returns malformed results fails in one
    place rather than three.
    """

    def __init__(
        self,
        host: str | None,
        model: str,
        dimensions: int,
        batch_size: int,
        client: ollama.Client | None = None,
    ) -> None:
        self._client = client if client is not None else ollama.Client(host=host)
        self._model = model
        self._dimensions = dimensions
        if batch_size < 1:
            raise ValueError("embedding batch_size must be positive")
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                response = self._client.embed(
                    model=self._model,
                    input=[format_embedding_input(text, self._model, "document") for text in batch],
                )
            except (ollama.RequestError, ollama.ResponseError) as error:
                raise RuntimeError(
                    f"Could not embed documents with Ollama model {self._model!r}: {error}"
                ) from error
            batch_embeddings = getattr(response, "embeddings", None)
            if not isinstance(batch_embeddings, (list, tuple)):
                raise TypeError(f"Ollama model {self._model!r} returned no valid embeddings field")
            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    f"Ollama returned {len(batch_embeddings)} embeddings for {len(batch)} chunks"
                )
            embeddings.extend(
                validate_embedding_vector(
                    embedding,
                    model=self._model,
                    dimensions=self._dimensions,
                )
                for embedding in batch_embeddings
            )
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
    """Docling backend, available on Linux/Docker only."""

    def __init__(
        self,
        ocr_languages: tuple[str, ...] = ("fr-FR", "en-US"),
        table_mode: str = "accurate",
    ) -> None:
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import (
                EasyOcrOptions,
                PdfPipelineOptions,
                TableFormerMode,
                TableStructureOptions,
            )
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as error:
            raise RuntimeError("Docling extraction dependencies are unavailable.") from error

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = True
        pipeline_options.ocr_options = EasyOcrOptions(languages=list(ocr_languages))
        pipeline_options.table_structure_options = TableStructureOptions(
            mode=(TableFormerMode.ACCURATE if table_mode == "accurate" else TableFormerMode.FAST),
            do_cell_matching=True,
        )
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            }
        )

    def extract(self, filepath: Path) -> str:
        result = self._converter.convert(str(filepath))
        return result.document.export_to_markdown()


class PyMuPDF4LLMExtractor:
    """PyMuPDF4LLM backend — clean Markdown without heavy ML dependencies.

    Built directly on top of PyMuPDF (fitz), so it runs fast on any CPU and
    requires no Docling/PyTorch installation. Outputs inferred headings,
    lists, and tables suitable for RAG ingestion.

    Margins crop page headers/footers (top/right/bottom/left in points) so
    running headers and page numbers do not pollute the extracted text.
    """

    def __init__(
        self,
        margins: tuple[int, int, int, int] = (0, 50, 0, 50),
        *,
        ocr_languages: tuple[str, ...] = ("fr-FR", "en-US"),
        ollama_host: str | None = None,
        vision_model: str = "qwen3-vl:2b",
    ) -> None:
        self._margins = margins
        self._ocr_languages = ocr_languages
        self._ollama_host = ollama_host
        self._vision_model = vision_model

    def extract(self, filepath: Path) -> str:
        try:
            import pymupdf4llm
        except ImportError as error:
            raise RuntimeError("pymupdf4llm is unavailable. Install it with `uv sync`.") from error

        page_chunks = pymupdf4llm.to_markdown(
            str(filepath),
            margins=self._margins,
            page_chunks=True,
        )
        pages: list[str] = []
        for chunk in page_chunks:
            text = _chunk_text(chunk).strip()
            page_number = _chunk_page(chunk) + 1
            if not text:
                page_index = page_number - 1
                with pymupdf.open(str(filepath)) as document:
                    if page_index < document.page_count:
                        with tempfile.TemporaryDirectory() as temp_dir:
                            image_path = Path(temp_dir) / f"page-{page_number}.png"
                            document[page_index].get_pixmap(dpi=144).save(str(image_path))
                            text = extract_image_text(
                                image_path,
                                host=self._ollama_host,
                                vision_model=self._vision_model,
                                languages=self._ocr_languages,
                            ).strip()
            if text:
                pages.append(f"## Page {page_number}\n{text}")
        return "\n\n".join(pages)


def _chunk_text(chunk: object) -> str:
    """Return the text from a pymupdf4llm PageChunk (dict or namedtuple)."""
    if hasattr(chunk, "text"):
        return chunk.text
    return chunk["text"]  # type: ignore[no-any-return]


def _chunk_page(chunk: object) -> int:
    """Return the zero-based page number from a pymupdf4llm PageChunk.

    PageChunk metadata may be a plain dict (``{"page": 3}``) or an object
    with a ``page`` attribute depending on the pymupdf4llm version. Only
    handling the dict form silently collapsed every page to page 1, so both
    shapes are accepted; unrecognized metadata falls back to 0 and the
    Markdown cleaner renumbers all-identical markers by occurrence order.
    """
    if hasattr(chunk, "metadata"):
        metadata = chunk.metadata
    else:
        metadata = chunk["metadata"]  # type: ignore[index]
    if isinstance(metadata, dict):
        return int(metadata.get("page", 0) or 0)
    page = getattr(metadata, "page", None)
    if page is not None:
        return int(page)
    return 0


class PyMuPDFDocumentExtractor:
    """PyMuPDF backend, the direct macOS path.

    PDFs are extracted with :class:`PyMuPDF4LLMExtractor` when it is
    importable, producing clean Markdown with inferred headings, lists, and
    tables. Images and other formats fall back to the native PyMuPDF path.
    The backend is named explicitly so that the extraction record can state
    which produced a given buffer.
    """

    def __init__(
        self,
        *,
        ocr_languages: tuple[str, ...] = ("fr-FR", "en-US"),
        ollama_host: str | None = None,
        vision_model: str = "qwen3-vl:2b",
    ) -> None:
        try:
            self._pymupdf4llm = PyMuPDF4LLMExtractor(
                ocr_languages=ocr_languages,
                ollama_host=ollama_host,
                vision_model=vision_model,
            )
        except Exception as error:
            raise RuntimeError(
                "pymupdf4llm is unavailable (%s). PDF ingestion now always "
                "uses pymupdf4llm Markdown output. Install it with `uv sync`."
            ) from error

    def extract(self, filepath: Path) -> str:
        suffix = filepath.suffix.lower()
        if suffix in {".txt", ".md", ".docx"}:
            return NativeDocumentExtractor().extract(filepath)
        if suffix == ".pdf":
            # PDF ingestion always uses pymupdf4llm Markdown output. There is
            # no fallback to raw PyMuPDF text, because that path produces no
            # headings and defeats the purpose of Markdown-based ingestion.
            return self._pymupdf4llm.extract(filepath)
        return extract_image_text(filepath)


class RoutedDocumentExtractor:
    """Route each document to the backend that can handle it.

    The router prefers Docling when it is importable, because it produces
    richer Markdown, and falls back to the native PyMuPDF path otherwise. The
    fallback is per-document, so one bad file does not switch the backend for
    the whole corpus.
    """

    def __init__(
        self,
        preferred: ExtractionBackend | None = None,
        *,
        ocr_languages: tuple[str, ...] = ("fr-FR", "en-US"),
        table_mode: str = "accurate",
        ollama_host: str | None = None,
        vision_model: str = "qwen3-vl:2b",
    ) -> None:
        self._native = NativeDocumentExtractor()
        self._preferred = preferred
        self._docling = None
        self._pymupdf = None
        self._ocr_languages = ocr_languages
        self._ollama_host = ollama_host
        self._vision_model = vision_model

        if preferred is not ExtractionBackend.PYMUPDF:
            try:
                self._docling = DoclingDocumentExtractor(ocr_languages, table_mode)
            except (ImportError, OSError) as error:
                self._docling = None
                LOGGER.warning(
                    "Docling is unavailable (%s); using PyMuPDF4LLM where available.",
                    error,
                )
            except Exception as error:  # noqa: BLE001 - third-party initialization varies
                self._docling = None
                LOGGER.warning(
                    "Docling is unavailable (%s); using PyMuPDF4LLM where available.",
                    error,
                )

        # PyMuPDF4LLM is now required for PDF ingestion. It must be importable
        # regardless of whether Docling is available, because the raw PyMuPDF
        # fallback produces no Markdown headings.
        try:
            self._pymupdf = PyMuPDFDocumentExtractor(
                ocr_languages=ocr_languages,
                ollama_host=ollama_host,
                vision_model=vision_model,
            )
        except Exception as error:
            self._pymupdf = None
            if preferred is ExtractionBackend.PYMUPDF:
                raise RuntimeError(
                    "pymupdf4llm is unavailable (%s). PDF ingestion now always "
                    "uses pymupdf4llm Markdown output. Install it with `uv sync`."
                ) from error
            LOGGER.warning(
                "pymupdf4llm is unavailable (%s). PDFs will use Docling if "
                "available, otherwise extraction will fail.",
                error,
            )

    @property
    def backend(self) -> ExtractionBackend:
        """Return the backend this router will use for PDF and image files."""
        if self._docling is not None:
            return ExtractionBackend.DOCLING
        if self._pymupdf is not None:
            return ExtractionBackend.PYMUPDF
        raise RuntimeError(
            "No PDF extraction backend is available. Install Docling or pymupdf4llm (`uv sync`)."
        )

    def extract(self, filepath: Path) -> str:
        suffix = filepath.suffix.lower()
        if suffix in {".txt", ".md", ".docx"}:
            return self._native.extract(filepath)
        if suffix == ".pdf":
            if self._docling is not None:
                try:
                    return self._docling.extract(filepath)
                except Exception as error:  # noqa: BLE001 - fallback must cover Docling failures
                    LOGGER.warning(
                        "Docling failed for %s (%s); attempting PyMuPDF4LLM fallback",
                        filepath,
                        error,
                    )
            if self._pymupdf is not None:
                return self._pymupdf.extract(filepath)
            raise RuntimeError(
                f"No PDF extraction backend available for {filepath}. "
                "Install Docling or pymupdf4llm (`uv sync`)."
            )
        if suffix in {".png", ".jpg"}:
            if self._docling is not None:
                try:
                    return self._docling.extract(filepath)
                except Exception as error:  # noqa: BLE001 - backend-specific image handling varies
                    LOGGER.warning(
                        "Docling failed for image %s (%s); attempting local vision/OCR",
                        filepath,
                        error,
                    )
            return extract_image_text(
                filepath,
                host=self._ollama_host,
                vision_model=self._vision_model,
                languages=self._ocr_languages,
            )
        return self._native.extract(filepath)


def extract_image_text(
    filepath: Path,
    *,
    host: str | None = None,
    vision_model: str = "qwen3-vl:2b",
    languages: tuple[str, ...] = ("fr-FR", "en-US"),
) -> str:
    language_locale_defaults = {
        "ar": "ar-SA",
        "cs": "cs-CZ",
        "da": "da-DK",
        "de": "de-DE",
        "en": "en-US",
        "es": "es-ES",
        "fr": "fr-FR",
        "it": "it-IT",
        "ja": "ja-JP",
        "ko": "ko-KR",
        "nl": "nl-NL",
        "no": "nb-NO",
        "pl": "pl-PL",
        "pt": "pt-BR",
        "ro": "ro-RO",
        "ru": "ru-RU",
        "sv": "sv-SE",
        "th": "th-TH",
        "tr": "tr-TR",
        "uk": "uk-UA",
        "vi": "vi-VT",
        "zh": "zh-Hans",
    }
    normalized_languages = list(
        dict.fromkeys(
            language_locale_defaults.get(language.lower(), language)
            for language in languages
            if language.strip()
        )
    )
    try:
        from ocrmac import ocrmac as ocrmac_impl
    except ImportError:
        ocrmac_impl = None

    if ocrmac_impl is not None:
        try:
            annotations = ocrmac_impl.OCR(
                str(filepath),
                recognition_level="fast",
                language_preference=normalized_languages,
            ).recognize()
        except TypeError:
            annotations = ocrmac_impl.OCR(
                str(filepath),
                recognition_level="fast",
            ).recognize()
        return "\n".join(text.strip() for text, _, _ in annotations if text.strip())

    try:
        client = ollama.Client(host=host)
        response = client.chat(
            model=vision_model,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Extract all text from this image as clean Markdown. "
                        "Preserve headings, lists, tables, and reading order. "
                        "Return Markdown only, with no commentary."
                    ),
                    "images": [str(filepath)],
                }
            ],
            options={"temperature": 0.0},
        )
    except Exception as error:
        raise RuntimeError(
            "Image extraction is unavailable. Install ocrmac on macOS or run "
            f"an Ollama vision model (`OLLAMA_VISION_MODEL={vision_model}`)."
        ) from error

    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Ollama vision model {vision_model!r} returned no image transcription.")
    return content.strip()


def extract_pdf_text(
    filepath: Path,
    *,
    languages: tuple[str, ...] = ("fr-FR", "en-US"),
    host: str | None = None,
    vision_model: str = "qwen3-vl:2b",
) -> str:
    with pymupdf.open(filepath) as document:
        pages = []
        with tempfile.TemporaryDirectory() as temp_dir:
            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()
                if not text:
                    image_path = Path(temp_dir) / f"page-{page_number}.png"
                    page.get_pixmap(dpi=144).save(str(image_path))
                    text = extract_image_text(
                        image_path,
                        host=host,
                        vision_model=vision_model,
                        languages=languages,
                    )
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
    if folder.is_dir():
        yield from sorted(
            path
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    elif folder.is_file() and folder.suffix.lower() in SUPPORTED_EXTENSIONS:
        yield folder
    else:
        raise NotADirectoryError(f"Documents path is not a directory or a supported file: {folder}")


@dataclass(frozen=True)
class ExtractionOutcome:
    """The result of extracting one source document into the buffer."""

    source: str
    backend: str
    md_path: Path
    text: str
    extracted: bool


def buffer_path_for(root: Path, backend: ExtractionBackend, source_path: Path) -> Path:
    """Return the buffer path for ``source_path`` under ``backend``.

    The source file name is preserved and flattened, with a short hash of the
    parent directory appended so two files with the same name in different
    folders do not collide. The original suffix is kept so the backend that
    produced the buffer stays visible from the file name alone.
    """
    digest = compute_sha256(str(source_path.parent).encode("utf-8"))[:8]
    stem = source_path.name[: -len(source_path.suffix)] if source_path.suffix else source_path.name
    return root / f"{stem}-{digest}{source_path.suffix}.md"


def extract_documents(
    folder: Path,
    settings: Settings,
    store: ChunkStore,
    *,
    document_extractor: object | None = None,
    backend: ExtractionBackend | None = None,
    force: bool = False,
    telemetry: RunTelemetry | None = None,
) -> tuple[int, int, int]:
    """Extract every supported document into the backend's Markdown buffer.

    Returns ``(extracted, skipped, failed)``. An unchanged source is skipped:
    its recorded modification time and size still match, so the extractor is
    never called for it.
    """
    telemetry = telemetry if telemetry is not None else RunTelemetry()
    if backend is None:
        backend = resolve_backend(getattr(settings, "extract_backend", "auto"))
    root = buffer_directory(settings.markdown_dir, backend)
    root.mkdir(parents=True, exist_ok=True)

    extractor = (
        document_extractor
        if document_extractor is not None
        else RoutedDocumentExtractor(
            backend,
            ocr_languages=getattr(settings, "ocr_languages", ("fr", "en")),
            table_mode=getattr(settings, "table_mode", "accurate"),
            ollama_host=getattr(settings, "ollama_host", None),
            vision_model=getattr(settings, "vision_model", "qwen3-vl:2b"),
        )
    )

    extracted = 0
    skipped = 0
    failed = 0
    seen: set[str] = set()

    for filepath in iter_documents(folder):
        source = str(filepath.resolve())
        seen.add(source)
        stat = filepath.stat()
        existing = store.get_extraction(source, backend.value)

        if existing is not None and not force:
            recorded_mtime = int(existing[4])
            md_path = Path(str(existing[2]))
            if recorded_mtime == stat.st_mtime_ns and md_path.exists():
                skipped += 1
                LOGGER.info(
                    "Skipped %s (unchanged). Use --force to overwrite.",
                    filepath,
                )
                continue

        try:
            with telemetry.measure("extract_ms"):
                started = time.perf_counter()
                raw = extractor.extract(filepath)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
            text = clean_and_merge_markdown(raw)
        except Exception as error:
            failed += 1
            LOGGER.exception("Extraction failed for %s", filepath)
            LOGGER.debug("Extraction error details: %s", error)
            continue

        if not text.strip():
            failed += 1
            LOGGER.warning("No text extracted for %s", filepath)
            continue

        md_path = buffer_path_for(root, backend, filepath)
        md_path.write_text(text, encoding="utf-8")
        store.record_extraction(
            source=source,
            backend=backend.value,
            md_path=str(md_path),
            source_sha256=compute_file_sha256(filepath),
            source_mtime_ns=stat.st_mtime_ns,
            md_sha256=compute_sha256(text.encode("utf-8")),
            table_count=count_markdown_tables(text),
            extraction_ms=elapsed_ms,
        )
        extracted += 1

    # Only purge orphans when processing a directory, not a single file.
    # Purging on a single-file run would delete every other buffer.
    if folder.is_dir():
        purge_orphan_buffers(store, backend, seen)
    return extracted, skipped, failed


def purge_orphan_buffers(
    store: ChunkStore,
    backend: ExtractionBackend,
    live_sources: set[str],
) -> int:
    """Delete buffers and records whose source no longer exists.

    An orphaned buffer must never be indexed as if it were a current document,
    so both the Markdown file and its bookkeeping row are removed.
    """
    removed = 0
    for record in store.list_extractions(backend.value):
        source = str(record[0])
        if source in live_sources:
            continue
        md_path = Path(str(record[2]))
        if md_path.exists():
            md_path.unlink()
        store.delete_extraction(source, backend.value)
        removed += 1
    if removed:
        LOGGER.info("Removed %d orphaned %s buffer(s)", removed, backend.value)
    return removed


def _embed_and_store_sources(
    sources: list[tuple[str, list[str]]],
    settings: Settings,
    ollama_client: ollama.Client,
    store: ChunkWriter,
    document_embedder: DocumentEmbedder | None = None,
) -> int:
    texts = [chunk for _, chunks in sources for chunk in chunks]
    embedder = document_embedder or _default_embedder(settings, ollama_client)
    embeddings = embedder.embed_documents(texts)
    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"Embedding provider returned {len(embeddings)} embeddings for {len(texts)} chunks"
        )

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


def _default_embedder(
    settings: Settings,
    client: ollama.Client | None = None,
) -> DocumentEmbedder:
    """Return the one Ollama document embedder every path uses.

    The host is only read when no client was supplied, so a caller that
    already owns a client does not need the setting at all.
    """
    return OllamaDocumentEmbedder(
        getattr(settings, "ollama_host", None),
        settings.embedding_model,
        settings.embedding_dimensions,
        settings.embedding_batch_size,
        client=client,
    )


def _resolve_profiler(settings: Settings) -> DocumentProfiler:
    """Return the profiler for the configured agent mode.

    The heuristic backend is the default and makes no model call, so the same
    document always profiles the same way.
    """
    mode = getattr(settings, "agent_mode", "heuristic")
    if mode == "llm":
        from duckdb_knowledge_base.agent_profiler import LlmProfiler

        return LlmProfiler(
            settings.ollama_host,
            settings.chat_model,
            fallback=HeuristicProfiler(),
        )
    return HeuristicProfiler()


def _load_document_text(
    filepath: Path,
    settings: Settings,
    store: ChunkStore,
    backend: ExtractionBackend,
) -> str:
    """Return the text to index for ``filepath``.

    When the Markdown buffer is enabled, a buffered document is read from the
    buffer instead of being extracted again. The buffer is the reviewable
    artifact, so re-indexing it after a manual edit must not require the
    original extractor to run again.
    """
    source = str(filepath.resolve())
    record = store.get_extraction(source, backend.value)
    if record is not None:
        md_path = Path(str(record[2]))
        if md_path.exists():
            return md_path.read_text(encoding="utf-8")
    return ""


def _record_document_state(
    store: ChunkStore,
    source: str,
    filepath: Path,
    backend: ExtractionBackend,
    quality_score: float,
    review_status: str,
    agent_profile: str | None,
    agent_rationale: str | None,
    chunk_count: int,
    ingestion_ms: int = 0,
    quality_reasons: str = "",
) -> None:
    """Record the indexed state of one document.

    A quarantined document still gets a row, with ``NEEDS_REVIEW``, so the
    audit view can list it and a later manual edit can be classified.
    ``record_indexed_document`` sets ``is_active`` from review status.
    """
    if not hasattr(store, "record_indexed_document"):
        return
    try:
        stat = filepath.stat()
    except OSError:
        stat = None
    store.record_indexed_document(
        source=source,
        sha256_hash=compute_file_sha256(filepath) if stat is not None else "",
        mtime_ns=stat.st_mtime_ns if stat is not None else 0,
        file_size=stat.st_size if stat is not None else 0,
        chunk_count=chunk_count,
        backend=backend.value,
        agent_profile=agent_profile,
        agent_rationale=agent_rationale,
        quality_score=quality_score,
        review_status=review_status,
        ingestion_ms=ingestion_ms,
        quality_reasons=quality_reasons,
        doc_type=Path(filepath).suffix.lower().lstrip(".") or "general",
        freshness_date=datetime.fromtimestamp(filepath.stat().st_mtime, UTC)
        if filepath.exists()
        else None,
    )


def _source_snapshot(filepath: Path) -> tuple[int, int, str]:
    stat = filepath.stat()
    return stat.st_mtime_ns, stat.st_size, compute_file_sha256(filepath)


def _document_metadata(
    filepath: Path,
    backend: ExtractionBackend,
    *,
    quality_score: float,
    review_status: str,
    agent_profile: str | None,
    agent_rationale: str | None,
    chunk_count: int,
    ingestion_ms: int,
    quality_reasons: str = "",
    content_sha256: str | None = None,
) -> dict[str, object]:
    stat = filepath.stat()
    return {
        "sha256_hash": compute_file_sha256(filepath),
        "mtime_ns": stat.st_mtime_ns,
        "file_size": stat.st_size,
        "chunk_count": chunk_count,
        "backend": backend.value,
        "agent_profile": agent_profile,
        "agent_rationale": agent_rationale,
        "ingestion_ms": ingestion_ms,
        "quality_reasons": quality_reasons,
        "quality_score": quality_score,
        "is_active": review_status == "APPROVED",
        "review_status": review_status,
        "doc_type": filepath.suffix.lower().lstrip(".") or "general",
        "freshness_date": datetime.fromtimestamp(filepath.stat().st_mtime, UTC),
        "content_sha256": content_sha256,
    }


def ingest_folder(
    folder: Path,
    settings: Settings,
    store: ChunkStore,
    *,
    document_embedder: DocumentEmbedder | None = None,
    document_extractor: "object | None" = None,
    profiler: DocumentProfiler | None = None,
    telemetry: RunTelemetry | None = None,
    force: bool = False,
    keep_missing: bool = False,
    verify_hashes: bool = False,
) -> IngestionSummary:
    if document_extractor is None:
        document_extractor = RoutedDocumentExtractor(
            resolve_backend_leniently(getattr(settings, "extract_backend", "auto")),
            ocr_languages=getattr(settings, "ocr_languages", ("fr", "en")),
            table_mode=getattr(settings, "table_mode", "accurate"),
            ollama_host=getattr(settings, "ollama_host", None),
            vision_model=getattr(settings, "vision_model", "qwen3-vl:2b"),
        )
    telemetry = telemetry if telemetry is not None else RunTelemetry()
    ollama_client = ollama.Client(host=settings.ollama_host)
    files = list(iter_documents(folder))
    failed_count = 0
    unchanged_count = 0
    modified_count = 0
    added_count = 0
    deleted_count = 0
    live_sources = {str(filepath.resolve()) for filepath in files}
    if hasattr(store, "list_indexed_documents"):
        deleted_count = sum(
            1 for row in store.list_indexed_documents() if str(row[0]) not in live_sources
        )
    if keep_missing:
        deleted_count = 0
        retained_missing_sources = (
            {
                str(row[0])
                for row in store.list_indexed_documents()
                if str(row[0]) not in live_sources
            }
            if hasattr(store, "list_indexed_documents")
            else set()
        )
    else:
        retained_missing_sources = set()

    supports_folder_replace = (
        hasattr(store, "replace_folder")
        and hasattr(settings, "embedding_model")
        and hasattr(settings, "embedding_dimensions")
    )
    if supports_folder_replace:
        staged_sources: dict[str, list[str]] = {}
        failed_sources: set[str] = set()
        empty_sources: set[str] = set()
        use_buffer = bool(getattr(settings, "markdown_buffer_enabled", False))
        backend = resolve_backend_leniently(getattr(settings, "extract_backend", "auto"))
        active_profiler = profiler if profiler is not None else _resolve_profiler(settings)
        min_score = float(getattr(settings, "quality_gate_min_score", 0.75))
        gate_enabled = bool(getattr(settings, "quality_gate_enabled", False))
        unchanged_sources: set[str] = set()
        document_metadata: dict[str, dict[str, object]] = {}
        source_snapshots: dict[str, tuple[int, int, str]] = {}

        for filepath in files:
            LOGGER.info("Parsing %s", filepath)
            source = str(filepath.resolve())
            document_started = time.perf_counter()
            source_snapshot = _source_snapshot(filepath)
            source_snapshots[source] = source_snapshot
            if (
                force
                and hasattr(store, "get_indexed_document")
                and store.get_indexed_document(source) is not None
            ):
                modified_count += 1
            if not force and hasattr(store, "get_indexed_document"):
                existing = store.get_indexed_document(source)
                if existing is not None:
                    stat = filepath.stat()
                    buffer_current = True
                    if use_buffer:
                        extraction = store.get_extraction(source, backend.value)
                        if extraction is None:
                            buffer_current = False
                        else:
                            md_path = Path(str(extraction[2]))
                            try:
                                indexed_content_hash = (
                                    str(existing[16]) if len(existing) > 16 else ""
                                )
                                buffer_current = (
                                    md_path.is_file()
                                    and indexed_content_hash == compute_file_sha256(md_path)
                                )
                            except OSError:
                                buffer_current = False
                    if (
                        int(existing[2]) == stat.st_mtime_ns
                        and int(existing[3]) == stat.st_size
                        and buffer_current
                        and (not verify_hashes or str(existing[1]) == compute_file_sha256(filepath))
                    ):
                        unchanged_sources.add(source)
                        unchanged_count += 1
                        continue
                    modified_count += 1
                else:
                    added_count += 1
            try:
                if use_buffer:
                    with telemetry.measure("parse_ms"):
                        markdown = _load_document_text(filepath, settings, store, backend)
                    if not markdown:
                        with telemetry.measure("parse_ms"):
                            markdown = document_extractor.extract(filepath)
                else:
                    with telemetry.measure("parse_ms"):
                        markdown = document_extractor.extract(filepath)
            except Exception as error:
                failed_count += 1
                failed_sources.add(source)
                LOGGER.exception("Extraction failed for %s; retaining existing chunks", filepath)
                LOGGER.debug("Extraction error details: %s", error)
                continue
            if _source_snapshot(filepath) != source_snapshot:
                failed_count += 1
                failed_sources.add(source)
                LOGGER.warning(
                    "Source changed during extraction; retaining existing chunks for %s",
                    filepath,
                )
                continue
            if not markdown.strip():
                empty_sources.add(source)
                document_metadata[source] = _document_metadata(
                    filepath,
                    backend,
                    quality_score=0.0,
                    review_status="NEEDS_REVIEW",
                    agent_profile=None,
                    agent_rationale=None,
                    chunk_count=0,
                    ingestion_ms=int((time.perf_counter() - document_started) * 1000),
                    quality_reasons="No text extracted",
                    content_sha256=hashlib.sha256(b"").hexdigest(),
                )
                LOGGER.warning("No text found; removing stale chunks for %s", filepath)
                continue

            with telemetry.measure("quality_gate_ms"):
                quality = compute_markdown_quality(markdown)
            if gate_enabled and quality.score < min_score:
                # The document keeps its metadata row so it can be restored
                # after a manual edit, but it contributes no chunks.
                LOGGER.warning(
                    "Quarantining %s (quality %.2f): %s",
                    filepath,
                    quality.score,
                    "; ".join(quality.reasons),
                )
                document_metadata[source] = _document_metadata(
                    filepath,
                    backend,
                    quality_score=quality.score,
                    review_status="NEEDS_REVIEW",
                    agent_profile=None,
                    agent_rationale=None,
                    chunk_count=0,
                    ingestion_ms=int((time.perf_counter() - document_started) * 1000),
                    quality_reasons="; ".join(quality.reasons),
                    content_sha256=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
                )
                empty_sources.add(source)
                continue

            with telemetry.measure("profile_ms"):
                profile = active_profiler.profile(markdown)

            with telemetry.measure("chunk_ms"):
                chunks = [
                    chunk
                    for chunk in chunk_text(
                        markdown,
                        chunk_size=settings.chunk_size,
                        overlap=settings.chunk_overlap,
                    )
                    if chunk.strip()
                ]
            if chunks:
                staged_sources[source] = chunks
                document_metadata[source] = _document_metadata(
                    filepath,
                    backend,
                    quality_score=quality.score,
                    review_status="APPROVED",
                    agent_profile=profile.name,
                    agent_rationale=profile.rationale,
                    chunk_count=len(chunks),
                    ingestion_ms=int((time.perf_counter() - document_started) * 1000),
                    content_sha256=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
                )
            else:
                empty_sources.add(source)

        if not staged_sources and not empty_sources and deleted_count == 0:
            telemetry.record_counter("chunk_count", 0)
            telemetry.record_counter("source_count", 0)
            telemetry.record_counter("added_count", added_count)
            telemetry.record_counter("modified_count", modified_count)
            telemetry.record_counter("unchanged_count", unchanged_count)
            telemetry.record_counter("deleted_count", 0)
            LOGGER.info(
                "No indexing changes; skipped %d unchanged file(s)",
                unchanged_count,
            )
            return IngestionSummary(
                0,
                added=added_count,
                updated=modified_count,
                skipped=unchanged_count,
                deleted=0,
                failed=failed_count,
            )

        embedding_staged_sources = dict(staged_sources)
        texts = [chunk for chunks in embedding_staged_sources.values() for chunk in chunks]
        embeddings: list[list[float]] = []
        if texts:
            with telemetry.measure("embed_ms"):
                embedder = document_embedder or _default_embedder(settings, ollama_client)
                embeddings = embedder.embed_documents(texts)

        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Embedding provider returned {len(embeddings)} embeddings for {len(texts)} chunks"
            )

        changed_during_processing: set[str] = set()
        for source in set(staged_sources) | empty_sources:
            snapshot = source_snapshots.get(source)
            if snapshot is None:
                continue
            try:
                if _source_snapshot(Path(source)) != snapshot:
                    changed_during_processing.add(source)
            except OSError:
                changed_during_processing.add(source)
        if changed_during_processing:
            for source in changed_during_processing:
                staged_sources.pop(source, None)
                empty_sources.discard(source)
                document_metadata.pop(source, None)
                failed_sources.add(source)
                failed_count += 1
                LOGGER.warning(
                    "Source changed while it was being processed; retaining existing chunks for %s",
                    source,
                )

        if (
            changed_during_processing
            and not staged_sources
            and not empty_sources
            and deleted_count == 0
        ):
            telemetry.record_counter("chunk_count", 0)
            telemetry.record_counter("source_count", 0)
            telemetry.record_counter("added_count", added_count)
            telemetry.record_counter("modified_count", modified_count)
            telemetry.record_counter("unchanged_count", unchanged_count)
            telemetry.record_counter("deleted_count", 0)
            return IngestionSummary(
                0,
                added=added_count,
                updated=modified_count,
                skipped=unchanged_count,
                deleted=0,
                failed=failed_count,
            )

        offset = 0
        replacements: list[tuple[str, list[tuple[str, list[float]]]]] = []
        for source, chunks in embedding_staged_sources.items():
            if source in changed_during_processing:
                offset += len(chunks)
                continue
            source_embeddings = embeddings[offset : offset + len(chunks)]
            replacements.append(
                (
                    source,
                    list(
                        zip(
                            chunks,
                            source_embeddings,
                            strict=True,
                        )
                    ),
                )
            )
            offset += len(chunks)
        replacements.extend((source, []) for source in empty_sources)

        retained_sources = (
            set(staged_sources)
            | failed_sources
            | unchanged_sources
            | empty_sources
            | retained_missing_sources
        )
        store.drop_vector_index()
        try:
            with telemetry.measure("duckdb_write_ms"):
                indexed = store.replace_folder(
                    replacements,
                    retained_sources,
                    document_metadata,
                )
        finally:
            try:
                with telemetry.measure("duckdb_write_ms"):
                    store.refresh_fts_index()
            finally:
                with telemetry.measure("duckdb_write_ms"):
                    store.create_vector_index()
        telemetry.record_counter("chunk_count", indexed)
        telemetry.record_counter("source_count", len(staged_sources))
        telemetry.record_counter("added_count", added_count)
        telemetry.record_counter("modified_count", modified_count)
        telemetry.record_counter("unchanged_count", unchanged_count)
        telemetry.record_counter("deleted_count", deleted_count)
        LOGGER.info(
            "Indexed %d chunks from %s; %d files failed extraction",
            indexed,
            folder,
            failed_count,
        )
        return IngestionSummary(
            indexed,
            added=added_count,
            updated=modified_count,
            skipped=unchanged_count,
            deleted=deleted_count,
            failed=failed_count,
        )

    indexed = 0
    pending_sources: list[tuple[str, list[str]]] = []
    pending_chunk_count = 0
    retained_sources = {str(filepath.resolve()) for filepath in files}

    def flush_pending() -> None:
        nonlocal indexed, pending_chunk_count
        if pending_sources:
            with telemetry.measure("embed_ms"):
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
                with telemetry.measure("parse_ms"):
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
            with telemetry.measure("chunk_ms"):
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
                with telemetry.measure("embed_ms"):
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
        with telemetry.measure("duckdb_write_ms"):
            store.reconcile_sources(retained_sources)
    finally:
        try:
            with telemetry.measure("duckdb_write_ms"):
                store.refresh_fts_index()
        finally:
            with telemetry.measure("duckdb_write_ms"):
                store.create_vector_index()
    telemetry.record_counter("chunk_count", indexed)
    LOGGER.info(
        "Indexed %d chunks from %s; %d files failed extraction",
        indexed,
        folder,
        failed_count,
    )
    return IngestionSummary(
        indexed,
        added=added_count,
        updated=modified_count,
        skipped=unchanged_count,
        deleted=deleted_count,
        failed=failed_count,
    )
