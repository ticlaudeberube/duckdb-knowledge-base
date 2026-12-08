"""Backend-aware Markdown extraction buffers.

The repository supports two PDF extraction backends and they do not produce
the same text:

* **Docling** (Docker/Linux) emits clean Markdown with real headings, pipe
  tables, and code fences.
* **PyMuPDF4LLM + Apple Vision OCR** (direct macOS) emits page-delimited
  Markdown with synthetic ``## Page N`` markers and inferred headings/lists/
  tables. Vision OCR currently covers standalone image files; scanned PDF pages
  and Docker image routing remain known gaps. Malformed rendered tables can
  still appear as one-column-per-line pipe fragments.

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
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

LOGGER = logging.getLogger(__name__)

#: Backends that can produce an extraction buffer.
BACKEND_DOCLING = "docling"
BACKEND_PYMUPDF = "pymupdf"

#: Non-breaking space, which PDF text layers frequently emit.
NON_BREAKING_SPACE = "\xa0"

#: Soft hyphen (U+00AD) inserted by typesetters inside words; not searchable.
SOFT_HYPHEN = "\u00ad"

#: Matches a Markdown table separator row.
_SEPARATOR_ROW = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")

#: Matches a synthetic page marker, e.g. ``## Page 1``.
_PAGE_MARKER = re.compile(r"^#{1,6}\s+Page\s+(\d+)\s*$", re.IGNORECASE)

#: Matches any Markdown heading line.
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")

#: Matches a table-of-contents dot-leader tail, e.g. ``.......... 1``.
#: Allows an optional trailing table pipe so ``|Title .... 1|`` also matches.
_DOT_LEADER = re.compile(r"\.{3,}\s*\d+\s*\|?\s*$")

#: Running headers/footers that repeat on every page. Explicit patterns only —
#: a generic "repeated line" rule would delete legitimate body repetition.
_BOILERPLATE: tuple[re.Pattern[str], ...] = (
    re.compile(r"^These materials are ©.*strictly prohibited\.?$", re.IGNORECASE),
    re.compile(r"^CHAPTER\s+\d+\s+.+\s+\d+$"),
    re.compile(r"^\d+\s+\*\*The Data Intelligence Platform.*\*\*$"),
    re.compile(r"^\*\*.+\*\*\s+\d+$"),
    re.compile(r"^\*\*Table of Contents\*\*\s+[ivx]+$", re.IGNORECASE),
    re.compile(r"^WILEY END USER LICENSE AGREEMENT$"),
    re.compile(r"^Go to www\.wiley\.com/go/eula.*$"),
)

#: Common compounds whose hyphen must survive dehyphenation of the space form.
_COMPOUND_HYPHENS = (
    "end-to-end",
    "AI-powered",
    "AI-driven",
    "data-driven",
    "data-intensive",
    "open-source",
    "real-time",
    "cross-team",
    "multi-hop",
    "top-k",
    "follow-up",
    "well-governed",
    "non-technical",
    "cohesive",
)

#: Inline HTML tags emitted by pymupdf4llm that carry no retrieval value.
_INLINE_TAG = re.compile(r"<(/?)(sup|sub|u|strong|em|b|i|span|a)[^>]*>", re.IGNORECASE)
_BR_TAG = re.compile(r"<br\s*/?>", re.IGNORECASE)
_ANY_TAG = re.compile(r"<[^>]+>")
_STRIKETHROUGH = re.compile(r"~~(.+?)~~")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?%\)\]])")

#: A line that is only a dot-leader / folio artefact.
_FOLIO_ONLY = re.compile(r"^[\s\.·…\d\s]+$")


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

    Deterministic, idempotent and lossless-by-design (no rewriting, no LLM):
    each pass is a pure function, so Docling output passes through as a
    near-no-op and PyMuPDF output is repaired. Order matters; each pass
    assumes the previous one ran:

    1. Unicode NFC; non-breaking spaces and soft hyphens removed.
    2. Running headers/footers and folio-only lines stripped.
    3. Synthetic page markers de-duplicated; all-identical markers renumbered.
    4. Line-break / space hyphenation joined back into words.
    5. Inline HTML, strikethrough, bullet glyphs and space-before-punctuation
       debris unwrapped; headings de-marked and depth capped at H4.
    6. Table-of-contents dot-leaders stripped from table rows.
    7. Tables split across a page boundary merged; mid-table separator rows
       dropped; trailing spaces removed; 3+ blank lines collapsed to one.
    """
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace(NON_BREAKING_SPACE, " ").replace(SOFT_HYPHEN, "")
    lines = cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = _strip_boilerplate(lines)
    lines = _dedupe_page_markers(lines)
    cleaned = _dehyphenate("\n".join(lines))
    cleaned = _strip_inline_markup(cleaned)
    lines = _normalize_structure(cleaned.split("\n"))
    lines = _merge_table_blocks(lines)
    lines = _collapse_blank_lines([line.rstrip() for line in lines])
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _strip_boilerplate(lines: list[str]) -> list[str]:
    """Drop running headers/footers and folio-only artefacts."""
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        if any(pattern.match(stripped) for pattern in _BOILERPLATE):
            continue
        if (
            stripped
            and not stripped.startswith(("|", "#", "-", "```"))
            and _FOLIO_ONLY.match(stripped)
        ):
            continue
        kept.append(line)
    return kept


def _dedupe_page_markers(lines: list[str]) -> list[str]:
    """Collapse consecutive duplicate markers; renumber all-identical markers."""
    numbers: list[int] = []
    for line in lines:
        match = _PAGE_MARKER.match(line.strip())
        if match:
            numbers.append(int(match.group(1)))
    renumber = len(numbers) > 1 and len(set(numbers)) == 1
    kept: list[str] = []
    counter = 0
    previous: int | None = None
    for line in lines:
        match = _PAGE_MARKER.match(line.strip())
        if match is None:
            kept.append(line)
            continue
        number = int(match.group(1))
        if not renumber and number == previous:
            continue
        previous = number
        counter += 1
        kept.append(f"## Page {counter if renumber else number}")
    return kept


def _dehyphenate(text: str) -> str:
    """Join words broken by line-break or space hyphenation.

    Known compounds (``end-to-end``, ``AI-powered``, …) are placeholder-
    protected so their hyphen survives the space-form rule.
    """
    protected = text
    for compound in _COMPOUND_HYPHENS:
        protected = protected.replace(compound, compound.replace("-", "\x00"))
    protected = re.sub(r"([A-Za-z])-\n\s*([A-Za-z])", r"\1\2", protected)
    protected = re.sub(r"([a-z])-\s+([a-z])", r"\1\2", protected)
    return protected.replace("\x00", "-")


def _strip_inline_markup(text: str) -> str:
    """Unwrap inline HTML/debris while keeping the words inside it."""
    text = re.sub(r"([a-z])-\s*\*\*([A-Z])\*\*\s*([a-z])", r"\1\2\3", text)
    text = _BR_TAG.sub(" ", text)
    text = _INLINE_TAG.sub("", text)
    text = _ANY_TAG.sub("", text)
    text = _STRIKETHROUGH.sub(r"\1", text)
    text = text.replace("**»**", "").replace("»", "")
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text


def _normalize_structure(lines: list[str]) -> list[str]:
    """Normalize bullets, headings and TOC dot-leaders line by line."""
    normalized: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and _DOT_LEADER.search(stripped):
            line = re.sub(r"\.{3,}\s*\d+", "", line)
            stripped = line.strip()
        heading = _HEADING.match(stripped)
        if heading and not _PAGE_MARKER.match(stripped):
            level = min(len(heading.group(1)), 4)
            title = heading.group(2).replace("**", "").replace("~~", "").strip()
            if title:
                normalized.append(f"{'#' * level} {title}")
                continue
        line = re.sub(r"^(\s*)-\s*»\s*", r"\1- ", line)
        normalized.append(line)
    return normalized


def _collapse_blank_lines(lines: list[str]) -> list[str]:
    """Collapse runs of 3+ blank lines to a single blank line."""
    collapsed: list[str] = []
    blanks = 0
    for line in lines:
        if not line.strip():
            blanks += 1
            if blanks <= 1:
                collapsed.append(line)
            continue
        blanks = 0
        collapsed.append(line)
    return collapsed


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
    """Remove a repeated header row from one run of pipe rows.

    Also drops separator rows that appear mid-table: only the row directly
    under the header is valid, so a separator left behind by a page break
    (e.g. a lone ``|---|`` between body rows) would otherwise make the
    merged block an invalid table.
    """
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
        if (
            index > 1
            and _SEPARATOR_ROW.match(block[index].strip())
            and len(block[index].strip()) > 1
        ):
            index += 1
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
