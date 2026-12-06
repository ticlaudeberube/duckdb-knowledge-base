import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ConversationStore
from duckdb_knowledge_base.evaluation import (
    calculate_metrics,
    compare_evaluations,
    load_evaluation_cases,
    run_evaluation,
)
from duckdb_knowledge_base.ingestion import ingest_folder
from duckdb_knowledge_base.rag import ask_chat, create_rag_pipeline
from duckdb_knowledge_base.store import ChunkStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="duckdb-knowledge-base",
        description="Build and query a local document RAG index.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_parser = commands.add_parser(
        "ingest",
        help="Index documents, text, Markdown, PDFs, and images from a folder",
    )
    ingest_parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="Folder to scan (defaults to RAG_INGEST_DIR or ./data/ingestion)",
    )

    ask_parser = commands.add_parser("ask", help="Ask a question about indexed documents")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int)

    chat_parser = commands.add_parser("chat", help="Start or continue a persisted chat")
    chat_parser.add_argument("--session", dest="session_id")
    chat_parser.add_argument("--new", action="store_true", help="Create a new chat session")
    chat_parser.add_argument("--top-k", type=int)

    evaluate_parser = commands.add_parser(
        "evaluate-multi-hop",
        help="Compare single-hop and feature-gated two-hop retrieval",
    )
    evaluate_parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("docs/evaluations/multi-hop-corpus.json"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()

    if args.command == "evaluate-multi-hop":
        cases = load_evaluation_cases(args.corpus)

        def context_limit(case) -> int:
            del case
            return max(
                settings.prompt_min_chars,
                (settings.context_length - settings.max_output_tokens)
                * settings.prompt_chars_per_token,
            )

        single_settings = replace(
            settings,
            multi_hop_enabled=False,
            max_hops=1,
        )
        two_hop_settings = replace(
            settings,
            multi_hop_enabled=True,
            max_hops=2,
        )
        with ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
        ) as store:
            single_pipeline = create_rag_pipeline(single_settings, store)
            single_runs = run_evaluation(
                cases,
                lambda case: single_pipeline.ask(case.question),
                context_limit_chars=context_limit,
            )
            two_hop_pipeline = create_rag_pipeline(two_hop_settings, store)
            two_hop_runs = run_evaluation(
                cases,
                lambda case: two_hop_pipeline.ask(case.question),
                context_limit_chars=context_limit,
            )

        single_metrics = calculate_metrics(cases, single_runs)
        two_hop_metrics = calculate_metrics(cases, two_hop_runs)
        print(
            json.dumps(
                compare_evaluations(single_metrics, two_hop_metrics),
                indent=2,
            )
        )
        return

    with ChunkStore(
        settings.database_path,
        settings.embedding_dimensions,
        settings.memory_limit,
        settings.retrieval_candidate_multiplier,
    ) as store:
        with ConversationStore(settings.database_path) as conversations:
            if args.command == "chat":
                if args.new:
                    session = conversations.create_session()
                else:
                    session = conversations.get_or_create_session(args.session_id)
                print(f"Chat session: {session.id}")
                try:
                    while True:
                        question = input("You: ").strip()
                        if not question:
                            continue
                        answer = ask_chat(
                            session.id,
                            question,
                            settings,
                            conversations,
                            store,
                            args.top_k or settings.top_k,
                        )
                        print(f"Assistant: {answer.text}")
                        if answer.sources:
                            print("Sources:")
                            for source in answer.sources:
                                print(f"- {source}")
                except (EOFError, KeyboardInterrupt):
                    print("\nChat ended.")
                return

        if args.command == "ingest":
            folder = args.folder or settings.documents_path
            count = ingest_folder(folder, settings, store)
            print(f"Indexed {count} chunks.")
        else:
            answer = create_rag_pipeline(settings, store).ask(
                args.question,
                args.top_k or settings.top_k,
            )
            print(answer.text)
            if answer.sources:
                print("\nSources:")
                for source in answer.sources:
                    print(f"- {source}")
