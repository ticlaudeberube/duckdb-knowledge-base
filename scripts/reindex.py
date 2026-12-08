"""Rebuild the DuckDB index and re-ingest every supported source document."""

from __future__ import annotations

import argparse
from pathlib import Path

from duckdb_knowledge_base.cli import main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild rag.duckdb and re-ingest every supported document."
    )
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="Optional folder to re-ingest (defaults to RAG_INGEST_DIR)",
    )
    return parser.parse_args()


def main_reindex() -> None:
    args = parse_args()
    answer = input("This rebuilds and replaces the existing DuckDB index. Continue? [y/N] ")
    if answer.strip().lower() not in {"y", "yes"}:
        print("Re-index cancelled.")
        return

    main(["rebuild", "--yes"])

    ingest_args = ["ingest", "--force"]
    if args.folder is not None:
        ingest_args.append(str(args.folder))
    main(ingest_args)


if __name__ == "__main__":
    main_reindex()
