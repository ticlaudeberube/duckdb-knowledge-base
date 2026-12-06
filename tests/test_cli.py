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
