import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from duckdb_knowledge_base.benchmark_diff import format_diff_markdown
from duckdb_knowledge_base.cache import DuckDBSemanticCache
from duckdb_knowledge_base.config import Settings
from duckdb_knowledge_base.conversation import ConversationStore
from duckdb_knowledge_base.database import open_database
from duckdb_knowledge_base.evaluation import (
    EvaluationRun,
    calculate_metrics,
    compare_evaluations,
    evaluation_case_results,
    latency_comparison,
    load_evaluation_cases,
    run_evaluation,
    telemetry_summary,
)
from duckdb_knowledge_base.extraction import (
    buffer_directory,
    describe_backend,
    resolve_backend,
)
from duckdb_knowledge_base.ingestion import extract_documents, ingest_folder
from duckdb_knowledge_base.rag import ask_chat, create_rag_pipeline
from duckdb_knowledge_base.store import ChunkStore
from duckdb_knowledge_base.telemetry import RunTelemetry, config_snapshot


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
    ingest_parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Run extraction before indexing; buffers are indexed only when "
            "RAG_MARKDOWN_BUFFER_ENABLED=true"
        ),
    )
    ingest_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-process every discovered file regardless of indexed metadata",
    )
    ingest_parser.add_argument(
        "--keep-missing",
        action="store_true",
        help="Keep indexed sources whose files are no longer present",
    )
    ingest_parser.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Verify SHA-256 hashes even when file size and mtime match",
    )

    commands.add_parser(
        "status",
        help="List indexed documents and ingestion metadata",
    )

    extract_parser = commands.add_parser(
        "extract",
        help="Extract documents into the backend's reviewable Markdown buffer",
    )
    extract_parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="Folder to scan (defaults to RAG_INGEST_DIR or ./data/ingestion)",
    )
    extract_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract every file regardless of its recorded hash",
    )

    ask_parser = commands.add_parser("ask", help="Ask a question about indexed documents")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int)
    ask_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass semantic cache lookup and writes for this question",
    )

    chat_parser = commands.add_parser("chat", help="Start or continue a persisted chat")
    chat_parser.add_argument("--session", dest="session_id")
    chat_parser.add_argument("--new", action="store_true", help="Create a new chat session")
    chat_parser.add_argument("--top-k", type=int)
    chat_parser.add_argument("--no-cache", action="store_true", help="Bypass semantic caching")

    cache_parser = commands.add_parser("cache", help="Manage semantic query cache entries")
    cache_commands = cache_parser.add_subparsers(dest="cache_command", required=True)
    cache_commands.add_parser("clear", help="Delete every cached answer")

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
    evaluate_parser.add_argument(
        "--output",
        type=Path,
        help="Write the JSON report to this file instead of stdout",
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
    evaluate_chat_parser.add_argument(
        "--output",
        type=Path,
        help="Write the JSON report to this file instead of stdout",
    )
    benchmark_parser = commands.add_parser(
        "benchmark-diff",
        help="Compare two evaluation reports and print a Markdown delta table",
    )
    benchmark_parser.add_argument("baseline", type=Path, help="Baseline evaluation JSON report")
    benchmark_parser.add_argument("candidate", type=Path, help="Candidate evaluation JSON report")
    return parser


def _telemetry_for(runs: list[EvaluationRun]) -> RunTelemetry:
    """Rebuild a telemetry collector from the per-case telemetry of a run set."""
    return RunTelemetry.from_blocks(run.telemetry for run in runs)


def _write_report(report: dict[str, object], output: Path | None) -> None:
    """Print an evaluation report, or write it to ``output`` when requested."""
    payload = json.dumps(report, indent=2)
    if output is None:
        print(payload)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload + "\n", encoding="utf-8")
    print(f"Wrote evaluation report to {output}")


def _record_evaluation_report(
    settings: Settings,
    corpus: Path,
    report: dict[str, object],
) -> None:
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
    ):
        store.record_evaluation_run(report, str(corpus.resolve()))


def _project_root() -> Path:
    """Return the repository root containing the installed source package."""
    return Path(__file__).resolve().parents[2]


def _resolve_project_input(path: Path) -> Path:
    """Resolve an existing input from cwd first, then from the project root."""
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path
    project_path = _project_root() / path
    if project_path.exists():
        return project_path
    return path


def _run_extraction(settings: Settings, folder: Path, force: bool) -> None:
    """Run the extraction stage and print a summary.

    The backend is resolved from the platform and the configured preference, so
    the same command produces the Docling buffer on Linux/Docker and the
    PyMuPDF buffer on macOS.
    """
    backend = resolve_backend(settings.extract_backend)
    with (
        open_database(settings) as connection,
        ChunkStore(
            settings.database_path,
            settings.embedding_dimensions,
            settings.memory_limit,
            settings.retrieval_candidate_multiplier,
            settings.embedding_model,
            connection=connection,
            rrf_min_score=settings.rrf_min_score,
        ) as store,
    ):
        extracted, skipped, failed = extract_documents(
            folder,
            settings,
            store,
            backend=backend,
            force=force,
        )
    print(f"Backend: {describe_backend(backend)}")
    print(f"Buffer: {buffer_directory(settings.markdown_dir, backend)}")
    print(f"Extracted: {extracted} | Skipped: {skipped} | Failed: {failed}")


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "benchmark-diff":
        baseline = _resolve_project_input(args.baseline)
        candidate = _resolve_project_input(args.candidate)
        print(format_diff_markdown(str(baseline), str(candidate)))
        return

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
        corpus = _resolve_project_input(args.corpus)
        cases = load_evaluation_cases(corpus)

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
                rrf_min_score=settings.rrf_min_score,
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
                evaluated_runs = [single_runs, two_hop_runs]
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
                evaluated_runs = [baseline_runs, contextualized_runs]

            run_telemetry = RunTelemetry()
            run_telemetry.capture_duckdb_stats(connection, str(settings.database_path))
            for runs in evaluated_runs:
                run_telemetry.merge(_telemetry_for(runs))
            duckdb_stats = run_telemetry.to_dict()

        if args.command == "evaluate-chat":
            baseline_metrics = calculate_metrics(cases, baseline_runs)
            contextualized_metrics = calculate_metrics(cases, contextualized_runs)
            report: dict[str, object] = {
                "command": "evaluate-chat",
                "config": config_snapshot(settings),
                "summary": {
                    **telemetry_summary(baseline_runs),
                    "peak_duckdb_mb": duckdb_stats["duckdb_memory_mb"]["TOTAL_MB"],
                    "db_file_mb": duckdb_stats["db_file_mb"],
                },
                "comparison": {
                    "recall_at_k_delta": (
                        contextualized_metrics.recall_at_k - baseline_metrics.recall_at_k
                    ),
                    "mrr_delta": (
                        contextualized_metrics.reciprocal_rank - baseline_metrics.reciprocal_rank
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
                    "telemetry": telemetry_summary(baseline_runs),
                    "cases": evaluation_case_results(cases, baseline_runs),
                },
                "contextualized": {
                    "metrics": asdict(contextualized_metrics),
                    "telemetry": telemetry_summary(contextualized_runs),
                    "cases": evaluation_case_results(cases, contextualized_runs),
                },
            }
            _write_report(report, args.output)
            _record_evaluation_report(settings, corpus, report)
            return

        single_metrics = calculate_metrics(cases, single_runs)
        two_hop_metrics = calculate_metrics(cases, two_hop_runs)
        comparison: dict[str, object] = compare_evaluations(single_metrics, two_hop_metrics)
        comparison["command"] = "evaluate-multi-hop"
        comparison["config"] = config_snapshot(settings)
        comparison["summary"] = {
            **telemetry_summary(single_runs),
            "single_p50_total_ms": telemetry_summary(single_runs)["p50_total_ms"],
            "two_hop_p50_total_ms": telemetry_summary(two_hop_runs)["p50_total_ms"],
            "peak_duckdb_mb": duckdb_stats["duckdb_memory_mb"]["TOTAL_MB"],
            "db_file_mb": duckdb_stats["db_file_mb"],
        }
        comparison["single_hop_cases"] = evaluation_case_results(cases, single_runs)
        comparison["two_hop_cases"] = evaluation_case_results(cases, two_hop_runs)
        _write_report(comparison, args.output)
        _record_evaluation_report(settings, corpus, comparison)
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
            rrf_min_score=settings.rrf_min_score,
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
                        use_cache=not args.no_cache,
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
            folder = (
                args.folder
                if args.folder is not None
                else _resolve_project_input(settings.documents_path)
            )
            if args.full:
                _run_extraction(settings, folder, args.force)
            summary = ingest_folder(
                folder,
                settings,
                store,
                force=args.force,
                keep_missing=args.keep_missing,
                verify_hashes=args.verify_hashes,
            )
            print(f"Indexed {summary} chunks.")
            print(summary.format_status())
        elif args.command == "extract":
            folder = (
                args.folder
                if args.folder is not None
                else _resolve_project_input(settings.documents_path)
            )
            _run_extraction(settings, folder, args.force)
        elif args.command == "status":
            documents = store.list_indexed_documents()
            if not documents:
                print("No indexed documents.")
            else:
                print("Indexed documents:")
                for row in documents:
                    source, _sha256_hash, _mtime_ns, file_size, chunk_count = row[:5]
                    status = str(row[11])
                    active = "active" if bool(row[10]) else "inactive"
                    print(
                        f"- {source} | {chunk_count} chunks | "
                        f"{file_size} bytes | {status} | {active}"
                    )
        elif args.command == "cache":
            cache = DuckDBSemanticCache(
                store,
                similarity_threshold=settings.cache_similarity_threshold,
                max_entries=settings.cache_max_entries,
            )
            if args.cache_command == "clear":
                print(f"Cleared {cache.clear()} cached answers.")
        else:
            answer = create_rag_pipeline(settings, store).ask(
                args.question,
                args.top_k or settings.top_k,
                use_cache=not args.no_cache,
            )
            print(answer.text)
            if answer.sources:
                print("\nSources:")
                for source in answer.sources:
                    print(f"- {source}")
