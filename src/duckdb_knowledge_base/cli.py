import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.ingestion import ingest_folder
from duckdb_knowledge_base.rag import create_rag_pipeline
from duckdb_knowledge_base.store import ChunkStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="duckdb-knowledge-base",
        description="Build and query a local document RAG index.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_parser = commands.add_parser("ingest", help="Index PDFs and images from a folder")
    ingest_parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="Folder to scan (defaults to RAG_INGEST_DIR or ./data/ingestion)",
    )

    ask_parser = commands.add_parser("ask", help="Ask a question about indexed documents")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, default=6)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()

    with ChunkStore(
        settings.database_path,
        settings.embedding_dimensions,
        settings.memory_limit,
    ) as store:
        if args.command == "ingest":
            folder = args.folder or settings.documents_path
            count = ingest_folder(folder, settings, store)
            print(f"Indexed {count} chunks.")
        else:
            answer = create_rag_pipeline(settings, store).ask(args.question, args.top_k)
            print(answer.text)
            if answer.sources:
                print("\nSources:")
                for source in answer.sources:
                    print(f"- {source}")
