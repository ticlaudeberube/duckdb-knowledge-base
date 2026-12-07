"""Upstream quality gate for extracted Markdown.

The gate scores a staged Markdown document before it is chunked or embedded.
A document that fails the gate is quarantined as ``NEEDS_REVIEW`` and listed
for manual correction instead of being silently indexed.

The scoring is pure text analysis: no model call, no network, and the same
input always produces the same score. That is what makes it usable as a CI
gate.

The encoding penalty deliberately counts *corruption*, not *non-ASCII
characters*. The PDF backends legitimately emit non-ASCII text — box-drawing
characters for rendered table borders, typographic quotes, and em dashes — and
one measured document is 4.2 % non-ASCII with **zero** replacement
characters. A penalty on the raw non-ASCII ratio would quarantine a perfectly
clean document, so the penalty targets replacement characters, control
characters, and common mojibake sequences instead.
"""

from __future__ import annotations

from dataclasses import dataclass

#: The replacement character emitted for an undecodable byte.
REPLACEMENT_CHARACTER = "�"

#: Control characters that never appear in legitimate extracted prose.
_CONTROL_CHARACTERS = "".join(chr(code) for code in range(32) if chr(code) not in "\t\n\r")

#: Common UTF-8-decoded-as-Latin-1 mojibake sequences.
_MOJIBAKE_SEQUENCES = ("â€™", "â€œ", "â€", "Ã©", "Ã¨", "Ã¡", "Ã¼", "Ã¶")

#: Characters used to draw table borders in rendered PDF output.
BOX_DRAWING_RANGE = (0x2500, 0x257F)

#: The minimum document length, in characters, for a document to be indexed.
MIN_CONTENT_CHARS = 200

#: Penalty applied when the corruption ratio exceeds the threshold.
CORRUPTION_PENALTY = 0.30

#: The corruption ratio above which the penalty applies.
CORRUPTION_RATIO_THRESHOLD = 0.02

#: Penalty applied when a table block has no valid separator row.
SEVERED_TABLE_PENALTY = 0.25

#: Penalty applied when a document is shorter than :data:`MIN_CONTENT_CHARS`.
MIN_CONTENT_PENALTY = 0.50


@dataclass(frozen=True)
class QualityResult:
    """The outcome of scoring one extracted document."""

    score: float
    reasons: tuple[str, ...]
    table_count: int
    corrupted_chars: int

    @property
    def approved(self) -> bool:
        """Return ``True`` when the document passed the gate."""
        return not self.reasons


def count_corrupted_characters(text: str) -> int:
    """Return the number of characters that indicate corrupted text.

    Three signals are counted: the Unicode replacement character, control
    characters that are not tab/newline/carriage-return, and the characters
    that make up a recognised mojibake sequence.
    """
    count = text.count(REPLACEMENT_CHARACTER)
    count += sum(1 for char in text if char in _CONTROL_CHARACTERS)
    for sequence in _MOJIBAKE_SEQUENCES:
        count += text.count(sequence) * len(sequence)
    return count


def count_box_drawing_chars(text: str) -> int:
    """Return the number of box-drawing characters in ``text``.

    These mark rendered table borders. They are informative rather than
    defective, so they are reported for the audit view but never penalized.
    """
    low, high = BOX_DRAWING_RANGE
    return sum(1 for char in text if low <= ord(char) <= high)


def _is_separator(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "|" not in stripped or "-" not in stripped:
        return False
    return all(char in "|:- \t" for char in stripped)


def _pipe_blocks(text: str) -> list[list[str]]:
    """Return every run of pipe-prefixed lines in ``text``."""
    lines = text.splitlines()
    blocks: list[list[str]] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            index += 1
            continue
        block_end = index
        while block_end < len(lines) and lines[block_end].strip().startswith("|"):
            block_end += 1
        blocks.append(lines[index:block_end])
        index = block_end
    return blocks


def count_severed_tables(text: str) -> int:
    """Return the number of pipe blocks that are missing a separator row.

    A well-formed Markdown table has a header row followed by a separator row.
    A pipe block without one is a severed table: it renders as a single column
    and its body rows lose their column alignment.
    """
    severed = 0
    for block in _pipe_blocks(text):
        if len(block) >= 2 and not _is_separator(block[1]):
            severed += 1
    return severed


def count_wellformed_tables(text: str) -> int:
    """Return the number of Markdown tables that have a valid separator row."""
    count = 0
    for block in _pipe_blocks(text):
        if len(block) >= 2 and _is_separator(block[1]):
            count += 1
    return count


def compute_markdown_quality(md_text: str) -> QualityResult:
    """Score one extracted Markdown document.

    The score starts at ``1.0`` and is clamped to ``[0.0, 1.0]``. Each penalty
    records a human-readable reason, because the audit view must show *why* a
    document was quarantined rather than only its score.
    """
    reasons: list[str] = []
    score = 1.0

    total_chars = len(md_text)
    corrupted = count_corrupted_characters(md_text)
    if total_chars:
        corruption_ratio = corrupted / total_chars
        if corruption_ratio > CORRUPTION_RATIO_THRESHOLD:
            score -= CORRUPTION_PENALTY
            reasons.append(
                f"corrupted characters at {corruption_ratio:.1%} of the document "
                f"({corrupted} characters)"
            )

    severed = count_severed_tables(md_text)
    if severed:
        score -= SEVERED_TABLE_PENALTY * severed
        reasons.append(f"{severed} table block(s) are missing a header separator row")

    if total_chars < MIN_CONTENT_CHARS:
        score -= MIN_CONTENT_PENALTY
        reasons.append(
            f"the document is only {total_chars} characters; at least "
            f"{MIN_CONTENT_CHARS} are required"
        )

    return QualityResult(
        score=round(max(0.0, min(1.0, score)), 4),
        reasons=tuple(reasons),
        table_count=count_wellformed_tables(md_text),
        corrupted_chars=corrupted,
    )
