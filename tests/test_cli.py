from pathlib import Path

from duckdb_knowledge_base.cli import _resolve_project_input, build_parser


def test_chat_parser_supports_session_and_new_flags() -> None:
    parser = build_parser()

    continuing = parser.parse_args(["chat", "--session", "session-1", "--top-k", "4"])
    new = parser.parse_args(["chat", "--new"])

    assert continuing.command == "chat"
    assert continuing.session_id == "session-1"
    assert continuing.top_k == 4
    assert new.command == "chat"
    assert new.new is True


def test_evaluation_parser_accepts_corpus_path(tmp_path) -> None:
    parser = build_parser()
    corpus = tmp_path / "corpus.json"

    args = parser.parse_args(["evaluate-multi-hop", "--corpus", str(corpus)])

    assert args.command == "evaluate-multi-hop"
    assert args.corpus == corpus


def test_chat_evaluation_parser_accepts_corpus_path(tmp_path) -> None:
    parser = build_parser()
    corpus = tmp_path / "chat-corpus.json"

    args = parser.parse_args(["evaluate-chat", "--corpus", str(corpus)])

    assert args.command == "evaluate-chat"
    assert args.corpus == corpus


def test_rebuild_parser_requires_explicit_confirmation() -> None:
    parser = build_parser()

    args = parser.parse_args(["rebuild"])

    assert args.command == "rebuild"
    assert args.yes is False


def test_evaluation_parsers_accept_an_output_path(tmp_path) -> None:
    parser = build_parser()
    output = tmp_path / "report.json"

    multi_hop = parser.parse_args(
        ["evaluate-multi-hop", "--corpus", "corpus.json", "--output", str(output)]
    )
    chat = parser.parse_args(["evaluate-chat", "--output", str(output)])

    assert multi_hop.output == output
    assert chat.output == output


def test_benchmark_diff_parser_accepts_two_report_paths(tmp_path) -> None:
    parser = build_parser()
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"

    args = parser.parse_args(["benchmark-diff", str(baseline), str(candidate)])

    assert args.command == "benchmark-diff"
    assert args.baseline == baseline
    assert args.candidate == candidate


def test_project_relative_corpus_resolves_outside_repository_cwd(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    resolved = _resolve_project_input(Path("docs/evaluations/multi-hop-corpus.json"))

    assert resolved.name == "multi-hop-corpus.json"
    assert resolved.is_file()


def test_ingest_parser_accepts_incremental_flags() -> None:
    parser = build_parser()

    args = parser.parse_args(["ingest", "--keep-missing", "--verify-hashes", "--force"])

    assert args.command == "ingest"
    assert args.keep_missing is True
    assert args.verify_hashes is True
    assert args.force is True


def test_status_parser() -> None:
    parser = build_parser()

    args = parser.parse_args(["status"])

    assert args.command == "status"


def test_ask_and_chat_parser_accept_cache_bypass() -> None:
    parser = build_parser()

    assert parser.parse_args(["ask", "question", "--no-cache"]).no_cache is True
    assert parser.parse_args(["chat", "--no-cache"]).no_cache is True


def test_cache_clear_parser() -> None:
    args = build_parser().parse_args(["cache", "clear"])

    assert args.command == "cache"
    assert args.cache_command == "clear"
