import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ConversationStore
from duckdb_knowledge_base.database import open_database
from duckdb_knowledge_base.evaluation import (
    calculate_metrics,
    compare_evaluations,
    evaluation_case_results,
    latency_comparison,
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

    rebuild_parser = commands.add_parser(
        "rebuild",
        help="Back up and remove the current database for offline reindexing",
    )
    rebuild_parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm database removal",
    )

    evaluate_parser = commands.add_parser(
        "evaluate-multi-hop",
        help="Compare single-hop and feature-gated two-hop retrieval",
    )
    evaluate_parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("docs/evaluations/multi-hop-corpus.json"),
    )
    evaluate_chat_parser = commands.add_parser(
        "evaluate-chat",
        help="Compare raw and conversation-contextualized chat retrieval",
    )
    evaluate_chat_parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("docs/evaluations/multi-hop-corpus.json"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()

    if args.command == "rebuild":
        if not args.yes:
            raise ValueError("Database rebuild requires --yes")
        database_path = settings.database_path
        if database_path.exists():
            if database_path.is_dir():
                raise ValueError(
                    f"Database path is a directory, not a DuckDB file: {database_path}"
                )
            timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup_path = database_path.with_name(f"{database_path.name}.backup-{timestamp}")
            shutil.move(str(database_path), str(backup_path))
            wal_path = Path(f"{database_path}.wal")
            if wal_path.exists():
                shutil.move(str(wal_path), str(Path(f"{backup_path}.wal")))
            print(f"Backed up existing database to {backup_path}")
        print("Run `ingest` to create and populate the new database.")
        return

    if args.command in {"evaluate-multi-hop", "evaluate-chat"}:
        cases = load_evaluation_cases(args.corpus)

        def context_limit(case) -> int:
            del case
            return max(
                settings.prompt_min_chars,
                (settings.context_length - settings.max_output_tokens)
                * settings.prompt_chars_per_token,
            )

        with (
            open_database(settings) as connection,
            ChunkStore(
                settings.database_path,
                settings.embedding_dimensions,
                settings.memory_limit,
                settings.retrieval_candidate_multiplier,
                settings.embedding_model,
                connection=connection,
            ) as store,
        ):
            if args.command == "evaluate-multi-hop":
                single_settings = replace(
                    settings,
                    multi_hop_enabled=False,
                    max_hops=1,
                    rewrite_enabled=False,
                )
                two_hop_settings = replace(
                    settings,
                    multi_hop_enabled=True,
                    max_hops=2,
                    rewrite_enabled=False,
                )
                single_pipeline = create_rag_pipeline(single_settings, store)
                single_runs = run_evaluation(
                    cases,
                    lambda case: single_pipeline.ask(case.question, history=case.history),
                    context_limit_chars=context_limit,
                )
                two_hop_pipeline = create_rag_pipeline(two_hop_settings, store)
                two_hop_runs = run_evaluation(
                    cases,
                    lambda case: two_hop_pipeline.ask(case.question, history=case.history),
                    context_limit_chars=context_limit,
                )
            else:
                if not any(case.history for case in cases):
                    raise ValueError(
                        "The chat evaluation corpus must include history for at least one case"
                    )
                baseline_settings = replace(
                    settings,
                    multi_hop_enabled=False,
                    max_hops=1,
                    rewrite_enabled=False,
                )
                contextualized_settings = replace(
                    settings,
                    multi_hop_enabled=False,
                    max_hops=1,
                    rewrite_enabled=True,
                )
                baseline_pipeline = create_rag_pipeline(baseline_settings, store)
                baseline_runs = run_evaluation(
                    cases,
                    lambda case: baseline_pipeline.ask(case.question, history=case.history),
                    context_limit_chars=context_limit,
                )
                contextualized_pipeline = create_rag_pipeline(
                    contextualized_settings,
                    store,
                )
                contextualized_runs = run_evaluation(
                    cases,
                    lambda case: contextualized_pipeline.ask(
                        case.question,
                        history=case.history,
                    ),
                    context_limit_chars=context_limit,
                )

        if args.command == "evaluate-chat":
            baseline_metrics = calculate_metrics(cases, baseline_runs)
            contextualized_metrics = calculate_metrics(cases, contextualized_runs)
            print(
                json.dumps(
                    {
                        "comparison": {
                            "recall_at_k_delta": (
                                contextualized_metrics.recall_at_k - baseline_metrics.recall_at_k
                            ),
                            "mrr_delta": (
                                contextualized_metrics.reciprocal_rank
                                - baseline_metrics.reciprocal_rank
                            ),
                            "answer_term_rate_delta": (
                                contextualized_metrics.expected_answer_term_rate
                                - baseline_metrics.expected_answer_term_rate
                            ),
                            "latency": latency_comparison(
                                baseline_metrics,
                                contextualized_metrics,
                            ),
                        },
                        "baseline": {
                            "metrics": asdict(baseline_metrics),
                            "cases": evaluation_case_results(cases, baseline_runs),
                        },
                        "contextualized": {
                            "metrics": asdict(contextualized_metrics),
                            "cases": evaluation_case_results(cases, contextualized_runs),
                        },
                    },
                    indent=2,
                )
            )
            return

        single_metrics = calculate_metrics(cases, single_runs)
        two_hop_metrics = calculate_metrics(cases, two_hop_runs)
        comparison: dict[str, object] = compare_evaluations(single_metrics, two_hop_metrics)
        comparison["single_hop_cases"] = evaluation_case_results(cases, single_runs)
        comparison["two_hop_cases"] = evaluation_case_results(cases, two_hop_runs)
        print(json.dumps(comparison, indent=2))
        return

    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
        ) as store,
        ConversationStore(
            settings.database_path,
            connection=connection,
        ) as conversations,
    ):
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
