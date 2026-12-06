from duckdb_knowledge_base.cli import build_parser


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
