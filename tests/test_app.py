from pathlib import Path

import pytest

from duckdb_knowledge_base.app import save_uploads


def test_save_uploads_writes_supported_files_to_documents_folder(tmp_path: Path) -> None:
    paths = save_uploads(
        tmp_path / "documents",
        [
            ("guide.PDF", b"pdf bytes"),
            ("notes.txt", b"text bytes"),
            ("readme.md", b"# Markdown"),
            ("guide.docx", b"docx bytes"),
        ],
    )

    assert paths == [
        tmp_path / "documents" / "guide.PDF",
        tmp_path / "documents" / "notes.txt",
        tmp_path / "documents" / "readme.md",
        tmp_path / "documents" / "guide.docx",
    ]
    assert paths[0].read_bytes() == b"pdf bytes"
    assert paths[1].read_bytes() == b"text bytes"


@pytest.mark.parametrize(
    "name",
    ["../outside.pdf", "folder\\outside.pdf", "notes.rtf"],
)
def test_save_uploads_rejects_unsafe_or_unsupported_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="Unsupported document filename"):
        save_uploads(tmp_path / "documents", [(name, b"content")])

    assert not (tmp_path / "outside.pdf").exists()


def test_save_uploads_validates_all_names_before_writing(tmp_path: Path) -> None:
    folder = tmp_path / "documents"

    with pytest.raises(ValueError, match="Unsupported document filename"):
        save_uploads(folder, [("guide.pdf", b"pdf"), ("notes.rtf", b"text")])

    assert not folder.exists()
