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


def ingest_folder(folder: Path, settings: Settings, store: ChunkStore) -> int:
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    ollama_client = ollama.Client(host=settings.ollama_host)
    indexed = 0

    for filepath in iter_documents(folder):
        LOGGER.info("Parsing %s", filepath)
        result = converter.convert(str(filepath))
        markdown = result.document.export_to_markdown()
        chunks = [chunk for chunk in chunk_text(markdown) if chunk.strip()]
        source = str(filepath.resolve())

        with store.replace_source(source):
            for start in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[start : start + BATCH_SIZE]
                embeddings = ollama_client.embed(
                    model=settings.embedding_model,
                    input=[
                        format_embedding_input(chunk, settings.embedding_model, "document")
                        for chunk in batch
                    ],
                ).embeddings
                if len(embeddings) != len(batch):
                    raise RuntimeError(
                        f"Ollama returned {len(embeddings)} embeddings for {len(batch)} chunks"
                    )
                if any(len(embedding) != settings.embedding_dimensions for embedding in embeddings):
                    raise ValueError(
                        f"Embedding model {settings.embedding_model!r} did not return "
                        f"{settings.embedding_dimensions}-dimensional vectors"
                    )
                store.insert_chunks(
                    [
                        (source, chunk, embedding)
                        for chunk, embedding in zip(batch, embeddings, strict=True)
                    ]
                )
                indexed += len(batch)

    store.refresh_fts_index()
    LOGGER.info("Indexed %d chunks from %s", indexed, folder)
    return indexed
