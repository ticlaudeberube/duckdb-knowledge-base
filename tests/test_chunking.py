import pytest

from duckdb_knowledge_base.chunking import (
    BLOCK_CODE,
    BLOCK_HEADING,
    BLOCK_PROSE,
    BLOCK_TABLE,
    chunk_text,
    count_content_headings,
    count_table_lines,
    heading_stack,
    is_page_marker,
    is_table_separator,
    parse_structural_blocks,
    split_markdown_table,
)


def test_chunk_text_applies_overlap() -> None:
    assert chunk_text("abcdefgh", chunk_size=5, overlap=2) == ["abcde", "defgh"]


def test_chunk_text_handles_empty_input() -> None:
    assert chunk_text("", chunk_size=1000, overlap=150) == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (5, -1), (5, 5)],
)
def test_chunk_text_rejects_invalid_sizes(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size, overlap)


def test_page_markers_are_recognized() -> None:
    assert is_page_marker("## Page 12")
    assert is_page_marker("### Page 3")
    assert not is_page_marker("## Setup with Docker")
    assert not is_page_marker("Page 12")


def test_table_separator_requires_a_dash() -> None:
    assert is_table_separator("| --- | --- |")
    assert is_table_separator("| :--- |")
    assert not is_table_separator("| a | b |")
    assert not is_table_separator("no pipes here")


def test_count_content_headings_excludes_page_markers() -> None:
    text = "## Page 1\nText\n\n## Page 2\nText\n\n# Real Heading\nText"

    assert count_content_headings(text) == 1


def test_count_table_lines_requires_a_separator_row() -> None:
    mangled = "| Country\n| Region\n| Population\n"
    wellformed = "| Country | Region |\n| --- | --- |\n| A | B |\n"

    assert count_table_lines(mangled) == 0
    assert count_table_lines(wellformed) == 3


def test_heading_stack_ignores_page_markers() -> None:
    text = "## Page 1\nText\n\n# Setup\nText\n\n## Usage\nText"

    # The page marker does not become a level, so "Setup" is the root.
    assert heading_stack(text) == ["Setup", "Usage"]


def test_parse_structural_blocks_tracks_headings_pages_and_tables() -> None:
    text = (
        "## Page 1\n"
        "# Setup\n"
        "Intro prose.\n"
        "\n"
        "| A | B |\n"
        "| --- | --- |\n"
        "| 1 | 2 |\n"
        "\n"
        "```python\n"
        "print('x')\n"
        "```\n"
        "\n"
        "## Page 2\n"
        "More prose.\n"
    )

    blocks = parse_structural_blocks(text)
    kinds = [block.kind for block in blocks]

    assert BLOCK_HEADING in kinds
    assert BLOCK_TABLE in kinds
    assert BLOCK_CODE in kinds
    assert BLOCK_PROSE in kinds

    table = next(block for block in blocks if block.kind == BLOCK_TABLE)
    assert table.heading_path == ("Setup",)
    assert table.page_number == 1

    prose = [block for block in blocks if block.kind == BLOCK_PROSE][-1]
    assert prose.page_number == 2


def test_split_markdown_table_repeats_the_header() -> None:
    lines = ["| A | B |", "| --- | --- |"] + [f"| {index} | value |" for index in range(20)]

    parts = split_markdown_table(lines, max_chars=120)

    assert len(parts) > 1
    for part in parts:
        assert part.startswith("| A | B |\n| --- | --- |")
        # No row is cut in half.
        for line in part.splitlines():
            assert line.startswith("|") and line.endswith("|")
