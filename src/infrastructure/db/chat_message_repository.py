from __future__ import annotations

from datetime import datetime

from src.domain.entities.chat import ChatMessage


class ChatMessageRepository:
    def __init__(self, db) -> None:
        self.db = db

    def add(self, message: ChatMessage) -> ChatMessage:
        with self.db.connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chat_messages(chat_id, role, content)
                VALUES(?, ?, ?)
                """,
                (message.chat_id, message.role, message.content),
            )
            conn.commit()
            row = conn.execute(
                """
                SELECT id, chat_id, role, content, created_at
                FROM chat_messages
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
        return ChatMessage(
            id=row["id"],
            chat_id=row["chat_id"],
            role=row["role"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def list_by_chat(self, chat_id: int) -> list[ChatMessage]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, chat_id, role, content, created_at
                FROM chat_messages
                WHERE chat_id = ?
                ORDER BY id
                """,
                (chat_id,),
            ).fetchall()
        return [
            ChatMessage(
                id=row["id"],
                chat_id=row["chat_id"],
                role=row["role"],
                content=row["content"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]
