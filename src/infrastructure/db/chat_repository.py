from __future__ import annotations

from datetime import datetime

from src.domain.entities.chat import Chat


class ChatRepository:
    def __init__(self, db) -> None:
        self.db = db

    def create(self) -> Chat:
        with self.db.connection() as conn:
            cursor = conn.execute("INSERT INTO chats DEFAULT VALUES")
            conn.commit()
            row = conn.execute(
                "SELECT id, created_at, updated_at FROM chats WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return Chat(
            id=row["id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def exists(self, chat_id: int) -> bool:
        with self.db.connection() as conn:
            row = conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return row is not None

    def list_all(self) -> list[Chat]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, updated_at
                FROM chats
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()
        return [
            Chat(
                id=row["id"],
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        ]

    def touch(self, chat_id: int) -> None:
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE chats SET updated_at = STRFTIME('%Y-%m-%d %H:%M:%f', 'now') WHERE id = ?",
                (chat_id,),
            )
            conn.commit()
