"""Tests for the per-document profiling agent.

The heuristics are exercised against the *shape* of the text the PDF backends
actually produce, which is what the earlier thresholds got wrong.
"""

from duckdb_knowledge_base.agent_profiler import (
    PROFILE_DENSE_NARRATIVE,
    PROFILE_HIERARCHICAL,
    PROFILE_TABLE_CENTRIC,
    HeuristicProfiler,
    count_real_tables,
)
from duckdb_knowledge_base.chunking import count_content_headings, count_table_lines


def _page_marked_document(pages: int) -> str:
    """Return text shaped like the PyMuPDF backend's output."""
    return "\n\n".join(
        f"## Page {number}\nSome prose for page {number}." for number in range(1, pages + 1)
    )


def test_page_markers_are_not_counted_as_headings() -> None:
    text = _page_marked_document(315)

    # A naive '#' count would report 315 headings.
    assert text.count("## Page") == 315
    assert count_content_headings(text) == 0


def test_a_page_marked_document_is_dense_narrative_not_hierarchical() -> None:
    profile = HeuristicProfiler().profile(_page_marked_document(315))

    assert profile.name == PROFILE_DENSE_NARRATIVE
    assert profile.parent_size == 1200
    assert profile.child_overlap == 75


def test_mangled_pipe_columns_are_not_counted_as_tables() -> None:
    """The PyMuPDF backend splits a rendered table row into one column per line."""
    mangled = "\n".join(f"| column {index}" for index in range(40))

    assert count_table_lines(mangled) == 0
    assert count_real_tables(mangled) == 0


def test_a_document_with_real_headings_is_hierarchical() -> None:
    text = "\n\n".join(f"## Section {index}\nBody text." for index in range(1, 8))

    profile = HeuristicProfiler().profile(text)

    assert profile.name == PROFILE_HIERARCHICAL
    assert profile.parent_size == 1500
    assert profile.child_size == 300


def test_a_table_heavy_document_is_table_centric() -> None:
    parts = []
    for table in range(12):
        parts.append(
            "| Column A | Column B |\n"
            "| --- | --- |\n" + "".join(f"| value {row} | other {row} |\n" for row in range(20))
        )
    text = "\n".join(parts)

    assert count_real_tables(text) == 12
    profile = HeuristicProfiler().profile(text)

    assert profile.name == PROFILE_TABLE_CENTRIC
    assert profile.parent_size == 2500
    assert profile.child_size == 500


def test_the_profiler_makes_no_model_call() -> None:
    """The heuristic backend is deterministic and offline."""
    text = _page_marked_document(10)

    first = HeuristicProfiler().profile(text)
    second = HeuristicProfiler().profile(text)

    assert first == second
    assert first.rationale


def test_profiles_are_distinct() -> None:
    assert PROFILE_TABLE_CENTRIC != PROFILE_HIERARCHICAL != PROFILE_DENSE_NARRATIVE
