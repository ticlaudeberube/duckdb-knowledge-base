import logging
from collections.abc import Iterator
from pathlib import Path

import ollama

from duckdb_knowledge_base.chunking import chunk_text
from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.embeddings import format_embedding_input
from duckdb_knowledge_base.store import ChunkStore

LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
BATCH_SIZE = 64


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
    store: ChunkStore,
) -> int:
    texts = [chunk for _, chunks in sources for chunk in chunks]
    embeddings = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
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
        if any(len(embedding) != settings.embedding_dimensions for embedding in batch_embeddings):
            raise ValueError(
                f"Embedding model {settings.embedding_model!r} did not return "
                f"{settings.embedding_dimensions}-dimensional vectors"
            )
        embeddings.extend(batch_embeddings)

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


def ingest_folder(folder: Path, settings: Settings, store: ChunkStore) -> int:
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    ollama_client = ollama.Client(host=settings.ollama_host)
    indexed = 0
    pending_sources: list[tuple[str, list[str]]] = []
    pending_chunk_count = 0
    files = list(iter_documents(folder))

    def flush_pending() -> None:
        nonlocal indexed, pending_chunk_count
        if pending_sources:
            indexed += _embed_and_store_sources(pending_sources, settings, ollama_client, store)
            pending_sources.clear()
            pending_chunk_count = 0

    store.drop_vector_index()
    try:
        for filepath in files:
            LOGGER.info("Parsing %s", filepath)
            result = converter.convert(str(filepath))
            markdown = result.document.export_to_markdown()
            chunks = [chunk for chunk in chunk_text(markdown) if chunk.strip()]
            source = str(filepath.resolve())

            if pending_sources and pending_chunk_count + len(chunks) > BATCH_SIZE:
                flush_pending()
            if len(chunks) >= BATCH_SIZE:
                flush_pending()
                indexed += _embed_and_store_sources(
                    [(source, chunks)], settings, ollama_client, store
                )
                continue
            pending_sources.append((source, chunks))
            pending_chunk_count += len(chunks)
            if pending_chunk_count >= BATCH_SIZE:
                flush_pending()
        flush_pending()
    finally:
        try:
            store.refresh_fts_index()
        finally:
            store.create_vector_index()
    LOGGER.info("Indexed %d chunks from %s", indexed, folder)
    return indexed
