"""Per-document chunk geometry profiling.

The profiler inspects an extracted document and picks the chunk geometry that
suits its structure and records that recommendation. Current ingestion still
uses the configured flat chunk window; the geometry becomes active only when
structural/parent-child chunking lands. It is deliberately deterministic by
default: the heuristic backend makes no model call, so the same document always
profiles the same way and the CI regression gate stays reproducible.

The heuristics are written against the *actual* output of the extraction
backends, not against an idealized Markdown document. Two corrections matter:

* **Page markers are not headings.** The PDF backends emit a synthetic
  ``## Page N`` marker per page, so a 315-page book would otherwise appear to
  have 315 headings and every document would classify as deeply structured.
  Headings are counted with :func:`count_content_headings`, which excludes
  page markers.
* **A pipe character is not a table.** The PyMuPDF backend frequently splits a
  rendered table row into one column per line, leaving runs of lines that
  contain ``|`` but no separator row. Counting those as table content would
  classify every document as table-centric. Table content is counted with
  :func:`count_table_lines`, which requires a valid separator row.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from duckdb_knowledge_base.chunking import count_content_headings, count_table_lines

LOGGER = logging.getLogger(__name__)

#: Profile names.
PROFILE_TABLE_CENTRIC = "TABLE_CENTRIC"
PROFILE_HIERARCHICAL = "HIERARCHICAL"
PROFILE_DENSE_NARRATIVE = "DENSE_NARRATIVE"

PROFILE_NAMES = (PROFILE_TABLE_CENTRIC, PROFILE_HIERARCHICAL, PROFILE_DENSE_NARRATIVE)

#: The geometry each profile selects.
PROFILE_GEOMETRY = {
    PROFILE_TABLE_CENTRIC: {"parent_size": 2500, "child_size": 500, "child_overlap": 50},
    PROFILE_HIERARCHICAL: {"parent_size": 1500, "child_size": 300, "child_overlap": 50},
    PROFILE_DENSE_NARRATIVE: {"parent_size": 1200, "child_size": 300, "child_overlap": 75},
}


@dataclass(frozen=True)
class DocumentProfile:
    """The chunk geometry chosen for one document."""

    name: str
    parent_size: int
    child_size: int
    child_overlap: int
    rationale: str


class DocumentProfiler(Protocol):
    """Assigns a :class:`DocumentProfile` to an extracted document."""

    def profile(self, text: str) -> DocumentProfile: ...


def count_real_tables(text: str) -> int:
    """Return the number of Markdown tables that have a valid separator row."""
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
        if block_end - index >= 2 and _is_separator(lines[index + 1]):
            count += 1
        index = block_end
    return count


def _is_separator(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "|" not in stripped or "-" not in stripped:
        return False
    return all(char in "|:- \t" for char in stripped)


class HeuristicProfiler:
    """Deterministic profiler that inspects the document's own structure.

    The thresholds are relative to the document's content, so they hold for a
    four-page memo and a three-hundred-page book alike:

    * **TABLE_CENTRIC** — at least 8 real tables, and table lines account for
      more than 15 % of the document's non-empty lines. The larger parent size
      keeps a financial or configuration table inside one context unit.
    * **HIERARCHICAL** — at least 5 real headings. The document has a section
      structure worth preserving.
    * **DENSE_NARRATIVE** — everything else, typically a scanned document with
      no markup at all. The larger overlap preserves narrative continuity.
    """

    def __init__(
        self,
        min_tables: int = 8,
        table_line_ratio: float = 0.15,
        min_headings: int = 5,
    ) -> None:
        self._min_tables = min_tables
        self._table_line_ratio = table_line_ratio
        self._min_headings = min_headings

    def profile(self, text: str) -> DocumentProfile:
        lines = [line for line in text.splitlines() if line.strip()]
        total_lines = len(lines)
        table_lines = count_table_lines(text)
        headings = count_content_headings(text)
        table_count = count_real_tables(text)

        table_ratio = table_lines / total_lines if total_lines else 0.0

        if table_count >= self._min_tables and table_ratio > self._table_line_ratio:
            return DocumentProfile(
                name=PROFILE_TABLE_CENTRIC,
                parent_size=2500,
                child_size=500,
                child_overlap=50,
                rationale=(
                    f"{table_count} tables covering {table_ratio:.1%} of the document's "
                    "lines; using wider parents so a table is not split mid-row"
                ),
            )

        if headings >= self._min_headings:
            return DocumentProfile(
                name=PROFILE_HIERARCHICAL,
                parent_size=1500,
                child_size=300,
                child_overlap=50,
                rationale=(
                    f"{headings} structural headings; using section-aware chunk "
                    "boundaries with the default parent-child geometry"
                ),
            )

        return DocumentProfile(
            name=PROFILE_DENSE_NARRATIVE,
            parent_size=1200,
            child_size=300,
            child_overlap=75,
            rationale=(
                f"no usable structure ({headings} headings, {table_count} tables); "
                "using a larger overlap to preserve narrative continuity"
            ),
        )


class LlmProfiler:
    """Profiler that asks the local chat model to name a profile.

    The model receives only the first 1,500 characters of the document. An
    unparsable or unknown answer falls back to the heuristic result rather
    than failing the document, which mirrors the per-chunk error isolation the
    graph extraction stage requires.
    """

    def __init__(
        self,
        host: str,
        model: str,
        fallback: DocumentProfiler | None = None,
        sample_chars: int = 1500,
    ) -> None:
        import ollama

        self._client = ollama.Client(host=host)
        self._model = model
        self._fallback = fallback if fallback is not None else HeuristicProfiler()
        self._sample_chars = sample_chars

    def profile(self, text: str) -> DocumentProfile:
        heuristic = self._fallback.profile(text)
        sample = text[: self._sample_chars]
        prompt = (
            "Classify the structure of this document excerpt. Reply with exactly "
            "one of TABLE_CENTRIC, HIERARCHICAL, or DENSE_NARRATIVE and nothing "
            "else.\n\n"
            "TABLE_CENTRIC: mostly tables or tabular data.\n"
            "HIERARCHICAL: has section headings and nested structure.\n"
            "DENSE_NARRATIVE: continuous prose with little markup.\n\n"
            f"Excerpt:\n{sample}"
        )
        try:
            response = self._client.chat(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
            )
            answer = response.message.content.strip().upper()
        except Exception as error:  # noqa: BLE001 - provider failures vary
            LOGGER.warning("Profiling model call failed (%s); using the heuristic", error)
            return heuristic

        for name in PROFILE_NAMES:
            if name in answer:
                geometry = PROFILE_GEOMETRY[name]
                return DocumentProfile(
                    name=name,
                    parent_size=geometry["parent_size"],
                    child_size=geometry["child_size"],
                    child_overlap=geometry["child_overlap"],
                    rationale=f"the model classified the document as {name}",
                )

        LOGGER.warning(
            "Profiling model returned an unusable answer (%r); using the heuristic", answer
        )
        return heuristic
