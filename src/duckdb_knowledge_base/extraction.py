"""Backend-aware Markdown extraction buffers.

The repository supports two PDF extraction backends and they do not produce
the same text:

* **Docling** (Docker/Linux) emits clean Markdown with real headings, pipe
  tables, and code fences.
* **PyMuPDF + Apple Vision OCR** (direct macOS) emits page-delimited plain
  text whose only headings are synthetic ``## Page N`` markers, and whose table
  rows are frequently split into one column per line.

Mixing the two in a single buffer directory would make the buffer ambiguous:
the same source file could exist twice with different content, and nothing
would record which backend produced which file. This module therefore keeps one
buffer directory per backend, under a configurable root::

    data/markdown/docling/<source>.md
    data/markdown/pymupdf/<source>.md

The backend is resolved from the platform and the available dependencies, so
the same configuration yields the Docling buffer on Linux and the PyMuPDF
buffer on macOS without any manual path editing.
"""

from __future__ import annotations

import hashlib
import logging
import platform
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

LOGGER = logging.getLogger(__name__)

#: Backends that can produce an extraction buffer.
BACKEND_DOCLING = "docling"
BACKEND_PYMUPDF = "pymupdf"

#: Non-breaking space, which PDF text layers frequently emit.
NON_BREAKING_SPACE = "\xa0"

#: Matches a Markdown table separator row.
_SEPARATOR_ROW = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")


class ExtractionBackend(StrEnum):
    """The extraction backend that produced a buffer."""

    DOCLING = BACKEND_DOCLING
    PYMUPDF = BACKEND_PYMUPDF

    @property
    def directory_name(self) -> str:
        """Return the buffer subdirectory name for this backend."""
        return self.value


def docling_available() -> bool:
    """Return ``True`` when the Docling backend can be imported."""
    try:
        import docling.document_converter  # noqa: F401
    except Exception:  # noqa: BLE001 - third-party import failures vary
        return False
    return True


def resolve_backend(requested: str = "auto") -> ExtractionBackend:
    """Resolve the extraction backend for the current platform.

    ``auto`` prefers Docling when it is importable, because it produces richer
    Markdown, and falls back to PyMuPDF otherwise. An explicit request for a
    backend that is unavailable is an error rather than a silent downgrade:
    the operator asked for specific output, and a different backend would
    write a differently shaped buffer under the same name.
    """
    if requested == ExtractionBackend.DOCLING:
        if not docling_available():
            raise RuntimeError(
                "The Docling extraction backend was requested but is unavailable. "
                "Install the optional dependency with "
                "`uv sync --extra docling` (Linux/Docker only), or set "
                "RAG_EXTRACT_BACKEND=pymupdf."
            )
        return ExtractionBackend.DOCLING
    if requested == ExtractionBackend.PYMUPDF:
        return ExtractionBackend.PYMUPDF
    if docling_available():
        return ExtractionBackend.DOCLING
    return ExtractionBackend.PYMUPDF


def resolve_backend_leniently(requested: str = "auto") -> ExtractionBackend:
    """Resolve the backend for a read path, downgrading an unavailable one.

    The extraction stage resolves the backend strictly, so an explicit request
    for an unavailable backend fails rather than writing a differently shaped
    buffer. A read path is different: when the backend that wrote the buffer is
    unavailable, the best available backend is used instead of refusing to
    index anything.
    """
    try:
        return resolve_backend(requested)
    except RuntimeError as error:
        LOGGER.warning("%s Falling back to the PyMuPDF backend.", error)
        return ExtractionBackend.PYMUPDF


def describe_backend(backend: ExtractionBackend) -> str:
    """Return a human-readable description of where ``backend`` runs."""
    if backend is ExtractionBackend.DOCLING:
        return "Docling (Docker/Linux)"
    return f"PyMuPDF4LLM + Apple Vision OCR ({platform.system()})"


def buffer_directory(root: Path, backend: ExtractionBackend) -> Path:
    """Return the buffer directory for ``backend`` under ``root``."""
    return root / backend.directory_name


def compute_sha256(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of the file at ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ExtractionRecord:
    """Bookkeeping for one extracted document."""

    source: str
    backend: str
    md_path: str
    source_sha256: str
    md_sha256: str
    source_mtime_ns: int
    table_count: int


def clean_and_merge_markdown(text: str) -> str:
    """Normalize extracted Markdown and repair tables split across pages.

    Three repairs are applied:

    1. Non-breaking spaces become ordinary spaces.
    2. A table that continues across a page boundary is merged back into one
       table. The signature is a repeated header row, which is what a page
       break in the middle of a table produces: the continuation repeats the
       header and its separator.
    3. Line endings are normalized to ``\\n`` and the file is written as UTF-8.
    """
    cleaned = text.replace(NON_BREAKING_SPACE, " ")
    lines = cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(_merge_table_blocks(lines))


def _merge_table_blocks(lines: list[str]) -> list[str]:
    """Return ``lines`` with repeated table headers removed.

    A table that spans a page boundary comes back as one run of pipe rows
    whose header appears twice. The repeated header and the separator beside
    it are dropped so the fragments become one continuous table.
    """
    merged: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            merged.append(lines[index])
            index += 1
            continue

        block_end = index
        while block_end < len(lines) and lines[block_end].strip().startswith("|"):
            block_end += 1
        merged.extend(_merge_table_block(lines[index:block_end]))
        index = block_end
    return merged


def _merge_table_block(block: list[str]) -> list[str]:
    """Remove a repeated header row from one run of pipe rows."""
    if len(block) < 2:
        return block

    header = block[0].strip()
    merged: list[str] = []
    index = 0
    while index < len(block):
        if index > 0 and block[index].strip() == header:
            # Drop the repeated header, the separator that follows it, and a
            # dangling separator that preceded it.
            index += 1
            if index < len(block) and _SEPARATOR_ROW.match(block[index].strip()):
                index += 1
            if merged and _SEPARATOR_ROW.match(merged[-1].strip()):
                merged.pop()
            continue
        merged.append(block[index])
        index += 1
    return merged


def count_markdown_tables(text: str) -> int:
    """Return the number of real Markdown tables in ``text``.

    A table is a header row followed by a separator row. Runs of pipe
    characters without a separator are mangled column fragments, not tables,
    and are not counted.
    """
    lines = text.splitlines()
    count = 0
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            index += 1
            continue
        block_end = index
        while block_end < len(lines) and lines[block_end].strip().startswith("|"):
            block_end += 1
        if block_end - index >= 2 and _SEPARATOR_ROW.match(lines[index + 1].strip()):
            count += 1
        index = block_end
    return count
