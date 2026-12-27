"""Local persistent chat history shared by this application instance."""

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


DATABASE_PATH = Path(__file__).resolve().parents[2] / "data" / "chat_history.sqlite3"
DEFAULT_SPECIALIST_ID = "general"


def _connect():
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize():
    with closing(_connect()) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                specialist_id TEXT NOT NULL DEFAULT 'general'
            )"""
        )
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(chats)").fetchall()
        }
        if "specialist_id" not in columns:
            connection.execute(
                "ALTER TABLE chats ADD COLUMN specialist_id TEXT NOT NULL DEFAULT 'general'"
            )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                metadata TEXT
            )"""
        )


def create_chat(messages, specialist_id: str = DEFAULT_SPECIALIST_ID):
    first_question = next(message["content"] for message in messages if message["role"] == "user")
    title = " ".join(first_question.split())[:70]
    chat_id = str(uuid.uuid4())
    clean_specialist = (
        specialist_id.strip()
        if isinstance(specialist_id, str) and specialist_id.strip()
        else DEFAULT_SPECIALIST_ID
    )
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO chats (id, title, created_at, updated_at, specialist_id) VALUES (?, ?, ?, ?, ?)",
            (chat_id, title, now, now, clean_specialist),
        )
        connection.executemany(
            "INSERT INTO messages (chat_id, role, content, metadata) VALUES (?, ?, ?, ?)",
            [
                (chat_id, message["role"], message["content"],
                 json.dumps(message["meta"], ensure_ascii=False) if "meta" in message else None)
                for message in messages
            ],
        )
    return chat_id


def append_message(chat_id, message):
    metadata = json.dumps(message["meta"], ensure_ascii=False) if "meta" in message else None
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO messages (chat_id, role, content, metadata) VALUES (?, ?, ?, ?)",
            (chat_id, message["role"], message["content"], metadata),
        )
        connection.execute(
            "UPDATE chats SET updated_at = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), chat_id),
        )


def list_chats(specialist_id: str | None = None):
    with closing(_connect()) as connection:
        if specialist_id is not None:
            clean_specialist = (
                specialist_id.strip()
                if isinstance(specialist_id, str) and specialist_id.strip()
                else DEFAULT_SPECIALIST_ID
            )
            rows = connection.execute(
                "SELECT id, title, updated_at, specialist_id FROM chats "
                "WHERE specialist_id = ? ORDER BY updated_at DESC, id",
                (clean_specialist,),
            )
        else:
            rows = connection.execute(
                "SELECT id, title, updated_at, specialist_id FROM chats "
                "ORDER BY updated_at DESC, id"
            )
        return [
            {
                "id": chat_id,
                "title": title,
                "updated_at": updated_at,
                "specialist_id": row_specialist_id,
            }
            for chat_id, title, updated_at, row_specialist_id in rows
        ]


def get_chat_specialist(chat_id: str) -> str | None:
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT specialist_id FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
    return row[0] if row else None


def load_messages(chat_id):
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT role, content, metadata FROM messages WHERE chat_id = ? ORDER BY id",
            (chat_id,),
        ).fetchall()
    messages = []
    for role, content, metadata in rows:
        message = {"role": role, "content": content}
        if metadata is not None:
            message["meta"] = json.loads(metadata)
        messages.append(message)
    return messages


def compact() -> tuple[int, int]:
    """VACUUM the chat history SQLite database and return (bytes_before, bytes_after)."""
    if not DATABASE_PATH.exists():
        return 0, 0
    before = DATABASE_PATH.stat().st_size
    connection = sqlite3.connect(DATABASE_PATH, isolation_level=None, timeout=10)
    try:
        connection.execute("VACUUM")
    finally:
        connection.close()
    after = DATABASE_PATH.stat().st_size
    return before, after
