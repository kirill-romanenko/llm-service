from __future__ import annotations

from datetime import datetime
import logging

from langchain_core.messages import AIMessage, HumanMessage

from src.application.models.agent_state import AgentState
from src.domain.entities.chat import ChatMessage
from src.domain.entities.response import ChatResponse
from src.infrastructure.db.chat_message_repository import ChatMessageRepository
from src.infrastructure.db.chat_repository import ChatRepository


logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, *, graph, chat_repository: ChatRepository, chat_message_repository: ChatMessageRepository) -> None:
        self._graph = graph
        self._chat_repository = chat_repository
        self._chat_message_repository = chat_message_repository

    def create_chat(self) -> int:
        chat_id = self._chat_repository.create().id
        logger.info("Created chat in service: chat_id=%s", chat_id)
        return chat_id

    def ask(self, *, chat_id: int, query: str) -> ChatResponse:
        logger.info("Processing chat request: chat_id=%s", chat_id)
        if not self._chat_repository.exists(chat_id):
            logger.warning("Chat not found in service: chat_id=%s", chat_id)
            raise ValueError(f"Chat {chat_id} not found")

        history = self._load_langchain_history(chat_id)
        logger.info("Loaded chat history: chat_id=%s message_count=%s", chat_id, len(history))

        state: AgentState = {
            "messages": [*history, HumanMessage(content=query)],
            "chat_id": chat_id,
            "user_query": query,
        }
        logger.info("Invoking workflow graph: chat_id=%s", chat_id)
        result = self._graph.invoke(state)
        response = ChatResponse(
            answer=result["final_answer"],
            documents=result.get("retrieved_documents", []),
        )
        self._chat_message_repository.add(ChatMessage(chat_id=chat_id, role="user", content=query))
        self._chat_message_repository.add(
            ChatMessage(chat_id=chat_id, role="assistant", content=response.answer)
        )
        self._chat_repository.touch(chat_id)
        logger.info(
            "Chat request completed: chat_id=%s documents_returned=%s answer_length=%s",
            chat_id,
            len(response.documents),
            len(response.answer),
        )
        return response

    def get_chat_history(self, chat_id: int) -> list[dict[str, str]]:
        if not self._chat_repository.exists(chat_id):
            raise ValueError(f"Chat {chat_id} not found")
        return [
            {"role": self._normalize_gradio_role(message.role), "content": message.content}
            for message in self._chat_message_repository.list_by_chat(chat_id)
            if message.role in {"user", "assistant", "system"}
        ]

    def list_chats(self) -> list[dict[str, int | str]]:
        chats = self._chat_repository.list_all()
        chat_summaries: list[dict[str, int | str]] = []
        for chat in chats:
            messages = self._chat_message_repository.list_by_chat(chat.id)
            first_user_message = next((message.content for message in messages if message.role == "user"), None)
            chat_summaries.append(
                {
                    "chat_id": chat.id,
                    "label": self._build_chat_label(chat.id, first_user_message, chat.updated_at),
                }
            )
        return chat_summaries

    def _load_langchain_history(self, chat_id: int) -> list[HumanMessage | AIMessage]:
        history: list[HumanMessage | AIMessage] = []
        for message in self._chat_message_repository.list_by_chat(chat_id):
            if message.role == "user":
                history.append(HumanMessage(content=message.content))
            elif message.role == "assistant":
                history.append(AIMessage(content=message.content))
        return history

    def _build_chat_label(self, chat_id: int, first_user_message: str | None, updated_at: datetime) -> str:
        if first_user_message:
            preview = first_user_message.strip().replace("\n", " ")
            preview = preview[:40].rstrip()
        else:
            preview = f"Chat {chat_id}"
        return f"{preview} [{updated_at.strftime('%Y-%m-%d %H:%M')}]"

    def _normalize_gradio_role(self, role: str) -> str:
        return role if role in {"user", "assistant", "system"} else "assistant"
