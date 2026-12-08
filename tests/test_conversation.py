from pathlib import Path
from types import SimpleNamespace

import pytest

from duckdb_knowledge_base.conversation import ChatService, ConversationStore


def test_conversation_store_lists_sessions_most_recent_first(tmp_path: Path) -> None:
    database_path = tmp_path / "sessions.duckdb"
    with ConversationStore(database_path) as store:
        first = store.create_session("First")
        second = store.create_session("Second")

        sessions = store.list_sessions()

    assert [session.id for session in sessions[:2]] == [second.id, first.id]


def test_conversation_store_reset_session_removes_messages(tmp_path: Path) -> None:
    database_path = tmp_path / "reset.duckdb"
    with ConversationStore(database_path) as store:
        session = store.create_session()
        store.append_message(session.id, "user", "Question", turn_index=1)
        store.append_message(
            session.id,
            "assistant",
            "Answer",
            turn_index=1,
            source_snapshot=["/docs/source.pdf"],
        )

        store.reset_session(session.id)

        assert store.load_recent_messages(session.id) == []


def test_conversation_store_persists_sessions_and_bounded_history(tmp_path: Path) -> None:
    database_path = tmp_path / "rag.duckdb"
    with ConversationStore(database_path) as store:
        session = store.create_session("Test chat")

        for turn in range(1, 7):
            store.append_message(
                session.id,
                "user",
                f"Question {turn}",
                turn_index=turn,
            )
            store.append_message(
                session.id,
                "assistant",
                f"Answer {turn}",
                turn_index=turn,
                source_snapshot=[f"/docs/source-{turn}.pdf"],
            )

        recent = store.load_recent_messages(session.id, history_turns=2)

    assert len(recent) == 4
    assert [message.role for message in recent] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [message.turn_index for message in recent] == [5, 5, 6, 6]
    assert recent[-1].source_snapshot == ["/docs/source-6.pdf"]


def test_conversation_store_rejects_invalid_role(tmp_path: Path) -> None:
    with ConversationStore(tmp_path / "rag.duckdb") as store:
        session = store.create_session()

        with pytest.raises(ValueError, match="role"):
            store.append_message(session.id, "system", "Not allowed")


def test_chat_service_appends_user_and_assistant_on_same_turn(tmp_path: Path) -> None:
    class FakePipeline:
        def __init__(self):
            self.calls = []

        def ask(self, question, top_k=6, history=None):
            self.calls.append((question, top_k, history))
            return SimpleNamespace(text="Grounded answer", sources=["/docs/guide.pdf"])

    database_path = tmp_path / "rag.duckdb"
    with ConversationStore(database_path) as store:
        session = store.create_session()
        pipeline = FakePipeline()
        service = ChatService(store, pipeline)

        answer = service.ask(session.id, "First question", top_k=3, history_turns=4)

        assert answer.text == "Grounded answer"
        assert len(pipeline.calls) == 1
        assert pipeline.calls[0][1:] == (3, [])
        messages = store.load_recent_messages(session.id, history_turns=4)

    assert [message.role for message in messages] == ["user", "assistant"]
    assert [message.turn_index for message in messages] == [1, 1]
    assert messages[-1].source_snapshot == ["/docs/guide.pdf"]


def test_chat_service_rejects_unknown_session(tmp_path: Path) -> None:
    class FakePipeline:
        def ask(self, question, top_k=6, history=None):
            return SimpleNamespace(text="No", sources=[])

    with ConversationStore(tmp_path / "rag.duckdb") as store:
        service = ChatService(store, FakePipeline())

        with pytest.raises(ValueError, match="Unknown chat session"):
            service.ask("missing-session", "Question")


def test_ask_chat_persists_turn_and_passes_recent_history(tmp_path: Path) -> None:
    from duckdb_knowledge_base.rag import ask_chat

    database_path = tmp_path / "rag.duckdb"
    settings = SimpleNamespace(
        ollama_host="http://localhost:11434",
        embedding_model="test",
        embedding_dimensions=3,
        chat_model="test-chat",
        context_length=4096,
        max_output_tokens=512,
        history_turns=2,
        prompt_min_chars=512,
        prompt_chars_per_token=4,
        top_k=6,
    )

    class FakePipeline:
        def ask(self, question, top_k=6, history=None):
            assert question == "Second question"
            assert top_k == 3
            assert len(history) == 2
            return SimpleNamespace(text="Second answer", sources=["/docs/second.pdf"])

    with ConversationStore(database_path) as store:
        session = store.create_session()
        store.append_message(session.id, "user", "First question", turn_index=1)
        store.append_message(
            session.id,
            "assistant",
            "First answer",
            turn_index=1,
            source_snapshot=["/docs/first.pdf"],
        )

        answer = ask_chat(
            session.id,
            "Second question",
            settings,
            store,
            object(),
            top_k=3,
            pipeline=FakePipeline(),
        )
        messages = store.load_recent_messages(session.id, history_turns=2)

    assert answer.text == "Second answer"
    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_stores_can_share_database_owner_connection(tmp_path: Path) -> None:
    from duckdb_knowledge_base.database import open_database
    from duckdb_knowledge_base.store import ChunkStore

    settings = SimpleNamespace(
        database_path=tmp_path / "shared.duckdb",
        memory_limit="1GB",
        embedding_dimensions=3,
        embedding_model="test",
        retrieval_candidate_multiplier=4,
    )

    with open_database(settings) as connection:
        with (
            ChunkStore(
                settings.database_path,
                settings.embedding_dimensions,
                settings.memory_limit,
                settings.retrieval_candidate_multiplier,
                settings.embedding_model,
                connection=connection,
            ),
            ConversationStore(
                settings.database_path,
                connection=connection,
            ) as conversations,
        ):
            session = conversations.create_session()
            assert conversations.get_session(session.id) is not None

        assert connection.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0] == 1
