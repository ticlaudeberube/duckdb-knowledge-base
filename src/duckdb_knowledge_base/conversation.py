import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, Self

import duckdb

from duckdb_knowledge_base.protocols import ChatHistoryMessage
from duckdb_knowledge_base.store import RetrievalFilter


@dataclass(frozen=True)
class ChatSession:
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ChatMessage:
    id: str
    session_id: str
    turn_index: int
    role: str
    content: str
    source_snapshot: list[str] | None
    created_at: datetime


class ChatPipeline(Protocol):
    def ask(
        self,
        question: str,
        top_k: int | None = None,
        history: Sequence[ChatHistoryMessage] | None = None,
        *,
        filters: RetrievalFilter | None = None,
        use_cache: bool = True,
    ): ...


class ConversationStore:
    def __init__(
        self,
        database_path: Path,
        *,
        connection: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        if connection is None:
            database_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = duckdb.connect(str(database_path))
            self._owns_connection = True
        else:
            self._connection = connection
            self._owns_connection = False
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id VARCHAR PRIMARY KEY,
                title VARCHAR NOT NULL,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL
            );
            """
        )
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id VARCHAR PRIMARY KEY,
                session_id VARCHAR NOT NULL,
                turn_index BIGINT NOT NULL,
                role VARCHAR NOT NULL,
                content VARCHAR NOT NULL,
                source_snapshot VARCHAR,
                created_at TIMESTAMP NOT NULL,
                UNIQUE (session_id, turn_index, role)
            );
            """
        )

    def close(self) -> None:
        if self._owns_connection:
            self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def create_session(self, title: str = "New chat") -> ChatSession:
        now = datetime.now(UTC)
        session_id = str(uuid.uuid4())
        self._connection.execute(
            """
            INSERT INTO chat_sessions (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            [session_id, title, now, now],
        )
        return ChatSession(session_id, title, now, now)

    def get_session(self, session_id: str) -> ChatSession | None:
        row = self._connection.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM chat_sessions
            WHERE id = ?
            """,
            [session_id],
        ).fetchone()
        if row is None:
            return None
        return ChatSession(str(row[0]), str(row[1]), row[2], row[3])

    def get_or_create_session(
        self, session_id: str | None = None, title: str = "New chat"
    ) -> ChatSession:
        if session_id:
            existing = self.get_session(session_id)
            if existing is not None:
                return existing
        return self.create_session(title)

    def list_sessions(self, limit: int = 20) -> list[ChatSession]:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = self._connection.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM chat_sessions
            ORDER BY updated_at DESC, created_at DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()
        return [ChatSession(str(row[0]), str(row[1]), row[2], row[3]) for row in rows]

    def reset_session(self, session_id: str) -> None:
        if self.get_session(session_id) is None:
            raise ValueError(f"Unknown chat session: {session_id}")
        now = datetime.now(UTC)
        self._connection.execute(
            "DELETE FROM chat_messages WHERE session_id = ?",
            [session_id],
        )
        self._connection.execute(
            "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
            [now, session_id],
        )

    def next_turn_index(self, session_id: str) -> int:
        row = self._connection.execute(
            """
            SELECT COALESCE(MAX(turn_index), 0)
            FROM chat_messages
            WHERE session_id = ?
            """,
            [session_id],
        ).fetchone()
        return int(row[0]) + 1

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        turn_index: int | None = None,
        source_snapshot: list[str] | None = None,
    ) -> ChatMessage:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be 'user' or 'assistant'")
        if not content.strip():
            raise ValueError("Message content must not be empty")
        if self.get_session(session_id) is None:
            raise ValueError(f"Unknown chat session: {session_id}")

        if turn_index is None:
            maximum = self._connection.execute(
                "SELECT COALESCE(MAX(turn_index), 0) FROM chat_messages WHERE session_id = ?",
                [session_id],
            ).fetchone()[0]
            turn_index = int(maximum) + (1 if role == "user" else 0)
            turn_index = max(turn_index, 1)

        now = datetime.now(UTC)
        message_id = str(uuid.uuid4())
        snapshot = json.dumps(source_snapshot) if source_snapshot is not None else None
        self._connection.execute(
            """
            INSERT INTO chat_messages (
                id, session_id, turn_index, role, content, source_snapshot, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [message_id, session_id, turn_index, role, content, snapshot, now],
        )
        self._connection.execute(
            "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
            [now, session_id],
        )
        return ChatMessage(
            message_id,
            session_id,
            turn_index,
            role,
            content,
            source_snapshot,
            now,
        )

    def load_recent_messages(self, session_id: str, history_turns: int = 4) -> list[ChatMessage]:
        if history_turns < 1:
            raise ValueError("history_turns must be positive")
        turn_rows = self._connection.execute(
            """
            SELECT DISTINCT turn_index
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY turn_index DESC
            LIMIT ?
            """,
            [session_id, history_turns],
        ).fetchall()
        if not turn_rows:
            return []
        turn_indexes = [int(row[0]) for row in reversed(turn_rows)]
        placeholders = ", ".join(["?"] * len(turn_indexes))
        rows = self._connection.execute(
            f"""
            SELECT id, session_id, turn_index, role, content, source_snapshot, created_at
            FROM chat_messages
            WHERE session_id = ? AND turn_index IN ({placeholders})
            ORDER BY turn_index ASC,
                     CASE role WHEN 'user' THEN 0 ELSE 1 END,
                     created_at ASC
            """,
            [session_id, *turn_indexes],
        ).fetchall()
        messages = []
        for row in rows:
            snapshot = json.loads(row[5]) if row[5] else None
            messages.append(
                ChatMessage(
                    str(row[0]),
                    str(row[1]),
                    int(row[2]),
                    str(row[3]),
                    str(row[4]),
                    snapshot,
                    row[6],
                )
            )
        return messages


class ChatService:
    def __init__(self, conversation_store: ConversationStore, pipeline: ChatPipeline) -> None:
        self._conversation_store = conversation_store
        self._pipeline = pipeline

    def ask(
        self,
        session_id: str,
        question: str,
        top_k: int | None = None,
        history_turns: int = 4,
        *,
        filters: RetrievalFilter | None = None,
        use_cache: bool = True,
    ):
        if not question.strip():
            raise ValueError("Question must not be empty")
        if self._conversation_store.get_session(session_id) is None:
            raise ValueError(f"Unknown chat session: {session_id}")

        history = self._conversation_store.load_recent_messages(session_id, history_turns)
        turn_index = self._conversation_store.next_turn_index(session_id)
        self._conversation_store.append_message(
            session_id,
            "user",
            question,
            turn_index=turn_index,
        )
        if filters is None and use_cache:
            answer = self._pipeline.ask(question, top_k, history)
        else:
            answer = self._pipeline.ask(
                question,
                top_k,
                history,
                filters=filters,
                use_cache=use_cache,
            )
        self._conversation_store.append_message(
            session_id,
            "assistant",
            answer.text,
            turn_index=turn_index,
            source_snapshot=answer.sources,
        )
        return answer
