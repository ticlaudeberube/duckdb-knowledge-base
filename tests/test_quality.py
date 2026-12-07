"""Tests for the upstream Markdown quality gate.

The gate counts *corruption*, not non-ASCII characters. The PDF backends
legitimately emit box-drawing characters for table borders and typographic
punctuation, so a non-ASCII ratio penalty would quarantine clean documents.
"""

from duckdb_knowledge_base.quality import (
    compute_markdown_quality,
    count_boilerplate_lines,
    count_box_drawing_chars,
    count_corrupted_characters,
    count_dot_leader_lines,
    count_duplicate_page_markers,
    count_html_tags,
    count_hyphenation_artifacts,
    count_severed_tables,
    count_wellformed_tables,
)


def _clean_document() -> str:
    body = "Ordinary extracted prose. " * 20
    return body


def test_a_clean_document_passes_the_gate() -> None:
    result = compute_markdown_quality(_clean_document())

    assert result.score == 1.0
    assert result.reasons == ()
    assert result.approved


def test_box_drawing_characters_do_not_penalize_a_document() -> None:
    """Rendered table borders are structure, not corruption."""
    text = _clean_document() + "\n" + ("┌───┬───┐\n│ a │ b │\n└───┴───┘\n" * 20)

    assert count_box_drawing_chars(text) > 100
    result = compute_markdown_quality(text)

    assert result.score == 1.0
    assert result.reasons == ()


def test_typographic_punctuation_does_not_penalize_a_document() -> None:
    text = _clean_document() + " “quoted” — em-dash ’apostrophe’"

    result = compute_markdown_quality(text)

    assert result.score == 1.0
    assert result.reasons == ()


def test_replacement_characters_trigger_the_corruption_penalty() -> None:
    text = _clean_document() + ("�" * 40)

    assert count_corrupted_characters(text) >= 40
    result = compute_markdown_quality(text)

    assert result.score < 1.0
    assert any("corrupted" in reason for reason in result.reasons)


def test_mojibake_triggers_the_corruption_penalty() -> None:
    text = _clean_document() + ("â€™" * 20)

    result = compute_markdown_quality(text)

    assert result.score < 1.0
    assert any("corrupted" in reason for reason in result.reasons)


def test_a_very_short_document_is_penalized() -> None:
    result = compute_markdown_quality("Too short to index.")

    assert result.score < 1.0
    assert any("characters" in reason for reason in result.reasons)


def test_a_table_without_a_separator_row_is_severed() -> None:
    mangled = "| Country | Region |\n| Afghanistan | Asia |\n| France | Europe |\n"

    assert count_severed_tables(mangled) == 1
    assert count_wellformed_tables(mangled) == 0


def test_a_wellformed_table_is_not_severed() -> None:
    wellformed = "| Country | Region |\n| --- | --- |\n| Afghanistan | Asia |\n"

    assert count_severed_tables(wellformed) == 0
    assert count_wellformed_tables(wellformed) == 1


def test_the_score_is_clamped_to_the_unit_interval() -> None:
    result = compute_markdown_quality("�" * 10)

    assert 0.0 <= result.score <= 1.0


def test_boilerplate_html_and_hyphenation_counters() -> None:
    text = (
        "These materials are © 2024 Wiley. Any dissemination is prohibited.\n"
        "Revolu- tionizing organ\u00adization with <sup>AI</sup>.\n"
    )
    assert count_boilerplate_lines(text) == 1
    assert count_html_tags(text) == 2
    assert count_hyphenation_artifacts(text) >= 2


def test_duplicate_page_markers_and_dot_leaders_are_counted() -> None:
    text = "## Page 1\nAlpha.\n## Page 1\nBeta.\n|About This Book ......... 1|\n"
    assert count_duplicate_page_markers(text) == 1
    assert count_dot_leader_lines(text) == 1


def test_heavily_polluted_document_is_penalized() -> None:
    lines = ["Ordinary prose sentence here."] * 20
    lines += ["These materials are © 2024 Wiley. Any dissemination is prohibited."] * 10
    lines += ["Revolu- tionizing organ\u00adization <sup>AI</sup> <u>note</u>."] * 10
    result = compute_markdown_quality("\n".join(lines))
    assert result.score < 1.0
    assert any("boilerplate" in reason for reason in result.reasons)


def test_the_gate_is_deterministic() -> None:
    text = _clean_document() + "| a | b |\n| --- | --- |\n"

    assert compute_markdown_quality(text) == compute_markdown_quality(text)
