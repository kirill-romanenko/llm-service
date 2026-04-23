from datetime import datetime

from pydantic import BaseModel


class Chat(BaseModel):
    id: int
    created_at: datetime
    updated_at: datetime


class ChatMessage(BaseModel):
    id: int | None = None
    chat_id: int
    role: str
    content: str
    created_at: datetime | None = None
