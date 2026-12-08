"""Chunking primitives for the knowledge base.

Two chunking strategies live here:

* :func:`chunk_text` is the original flat character-window splitter. It stays
  the default so the recorded benchmark baseline stays comparable.
* :func:`split_markdown_table` and :func:`parse_structural_blocks` implement
  the structure-aware primitives used by the profiling agent and the quality
  gate.

The structural primitives exist because the raw text produced by the PDF
backends is not uniform. The Docling backend emits clean Markdown with real
``#`` headings and pipe tables, while the PyMuPDF backend emits page-delimited
Markdown whose only guaranteed headings are the synthetic ``## Page N`` markers
and whose rendered tables may be mangled into one column per line. Code that
reasons about "headings" or "tables" must therefore use these helpers rather
than counting ``#`` or ``|`` characters directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Matches the synthetic page marker emitted by the PDF extraction stage.
PAGE_MARKER_PATTERN = re.compile(r"^#{1,6}\s+Page\s+(\d+)\s*$", re.IGNORECASE)

#: Matches a Markdown table separator row such as ``| --- | :--- |``.
TABLE_SEPARATOR_PATTERN = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")

#: Matches a table row that both starts and ends with a pipe.
TABLE_ROW_PATTERN = re.compile(r"^\s*\|.*\|\s*$")

#: Block kinds produced by :func:`parse_structural_blocks`.
BLOCK_HEADING = "heading"
BLOCK_PAGE = "page"
BLOCK_TABLE = "table"
BLOCK_CODE = "code"
BLOCK_PROSE = "prose"


def is_page_marker(line: str) -> bool:
    """Return ``True`` when ``line`` is a synthetic ``## Page N`` marker.

    Page markers carry provenance, not structure. Counting them as headings
    makes every multi-page document look deeply nested and pollutes the
    contextual header with values such as ``Section: Page 42``.
    """
    return PAGE_MARKER_PATTERN.match(line.strip()) is not None


def is_table_separator(line: str) -> bool:
    """Return ``True`` when ``line`` is a Markdown table separator row.

    A separator row is what makes a run of pipe characters an actual table.
    Requiring one is what keeps prose that merely contains a pipe character
    from being counted as table content.
    """
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return False
    if not TABLE_SEPARATOR_PATTERN.match(stripped):
        return False
    # A separator row must contain at least one dash, otherwise a single
    # "|" would satisfy the character class.
    return "-" in stripped


def is_table_row(line: str) -> bool:
    """Return ``True`` when ``line`` looks like a Markdown table row."""
    return bool(TABLE_ROW_PATTERN.match(line))


def count_table_lines(text: str) -> int:
    """Return the number of lines that belong to a real Markdown table.

    A table is a header row, a separator row, and zero or more body rows. The
    count is only meaningful for lines inside such a block, so stray pipe
    characters in prose are excluded.
    """
    lines = text.splitlines()
    total = 0
    index = 0
    while index < len(lines):
        if not is_table_row(lines[index]):
            index += 1
            continue
        block_end = index
        while block_end < len(lines) and is_table_row(lines[block_end]):
            block_end += 1
        if block_end - index >= 2 and is_table_separator(lines[index + 1]):
            total += block_end - index
        index = block_end
    return total


def count_content_headings(text: str) -> int:
    """Return the number of structural headings in ``text``.

    Synthetic page markers are excluded: they record where a page ended, not
    which section the text belongs to.
    """
    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue
        if is_page_marker(stripped):
            continue
        if re.match(r"^#{1,6}\s+\S", stripped):
            count += 1
    return count


def heading_stack(text: str) -> list[str]:
    """Return the deepest heading path in ``text``.

    Page markers are skipped, so the result describes the document's real
    section structure rather than its page count.
    """
    stack: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("#") or is_page_marker(stripped):
            continue
        match = re.match(r"^(#{1,6})\s+(.*\S)\s*$", stripped)
        if match is None:
            continue
        level = len(match.group(1))
        stack = stack[: level - 1]
        stack.append(match.group(2))
    return stack


@dataclass(frozen=True)
class StructuralBlock:
    """One typed block of a document."""

    kind: str
    text: str
    heading_path: tuple[str, ...] = ()
    page_number: int | None = None


def parse_structural_blocks(text: str) -> list[StructuralBlock]:
    """Parse ``text`` into typed structural blocks.

    The parser tracks the active heading stack and the current page number so
    that a block carries the section context it belongs to. Page markers update
    the page number only; they never enter the heading stack.
    """
    blocks: list[StructuralBlock] = []
    stack: list[str] = []
    page_number: int | None = None
    lines = text.splitlines()

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        page_match = PAGE_MARKER_PATTERN.match(stripped)
        if page_match:
            page_number = int(page_match.group(1))
            index += 1
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.*\S)\s*$", stripped)
        if heading_match:
            level = len(heading_match.group(1))
            stack = stack[: level - 1]
            stack.append(heading_match.group(2))
            blocks.append(
                StructuralBlock(
                    kind=BLOCK_HEADING,
                    text=stripped,
                    heading_path=tuple(stack),
                    page_number=page_number,
                )
            )
            index += 1
            continue

        if stripped.startswith("```"):
            fence_end = index + 1
            while fence_end < len(lines) and not lines[fence_end].strip().startswith("```"):
                fence_end += 1
            fence_end = min(fence_end + 1, len(lines))
            blocks.append(
                StructuralBlock(
                    kind=BLOCK_CODE,
                    text="\n".join(lines[index:fence_end]),
                    heading_path=tuple(stack),
                    page_number=page_number,
                )
            )
            index = fence_end
            continue

        if is_table_row(stripped):
            block_end = index
            while block_end < len(lines) and is_table_row(lines[block_end]):
                block_end += 1
            block_text = "\n".join(lines[index:block_end])
            is_table = block_end - index >= 2 and is_table_separator(lines[index + 1])
            blocks.append(
                StructuralBlock(
                    kind=BLOCK_TABLE if is_table else BLOCK_PROSE,
                    text=block_text,
                    heading_path=tuple(stack),
                    page_number=page_number,
                )
            )
            index = block_end
            continue

        paragraph_end = index
        while paragraph_end < len(lines) and lines[paragraph_end].strip():
            candidate = lines[paragraph_end].strip()
            if paragraph_end > index and (
                candidate.startswith(("#", "```"))
                or is_table_row(candidate)
                or PAGE_MARKER_PATTERN.match(candidate)
            ):
                break
            paragraph_end += 1
        blocks.append(
            StructuralBlock(
                kind=BLOCK_PROSE,
                text="\n".join(lines[index:paragraph_end]),
                heading_path=tuple(stack),
                page_number=page_number,
            )
        )
        index = paragraph_end

    return blocks


def split_markdown_table(
    table_lines: list[str],
    max_chars: int,
    heading_prefix: str = "",
) -> list[str]:
    """Split a Markdown table between rows, repeating the header on each part.

    A table is never cut mid-row. When the table is longer than ``max_chars``
    the body rows are divided into parts and the header rows are prepended to
    every part, so each chunk remains interpretable on its own.
    """
    if len(table_lines) <= 2:
        return ["\n".join(table_lines)]

    header = "\n".join(table_lines[:2])
    base_prefix = f"{heading_prefix}\n\n{header}" if heading_prefix else header
    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(base_prefix)

    for row in table_lines[2:]:
        row_cost = len(row) + 1
        if current_rows and (current_len + row_cost > max_chars):
            chunks.append(base_prefix + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(base_prefix) + row_cost
        else:
            current_rows.append(row)
            current_len += row_cost

    if current_rows:
        chunks.append(base_prefix + "\n" + "\n".join(current_rows))

    return chunks


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split ``text`` into overlapping character windows.

    This is the original flat splitter and stays the default strategy, so the
    recorded benchmark baseline stays comparable.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks
