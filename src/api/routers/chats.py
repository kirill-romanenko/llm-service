from fastapi import APIRouter, HTTPException, Request
import logging
from pydantic import BaseModel, Field

from src.domain.entities.response import ChatResponse

router = APIRouter(tags=["chats"])
logger = logging.getLogger(__name__)


class CreateChatResponse(BaseModel):
    chat_id: int


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)


@router.post("/chats", response_model=CreateChatResponse)
def create_chat(request: Request) -> CreateChatResponse:
    chat_id = request.app.state.container.chat_service.create_chat()
    logger.info("Chat created: chat_id=%s", chat_id)
    return CreateChatResponse(chat_id=chat_id)


@router.post("/chats/{chat_id}/messages", response_model=ChatResponse)
def send_message(chat_id: int, payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        logger.info("Received chat message: chat_id=%s query_length=%s", chat_id, len(payload.query))
        return request.app.state.container.chat_service.ask(chat_id=chat_id, query=payload.query)
    except ValueError as exc:
        logger.warning("Chat not found while sending message: chat_id=%s", chat_id)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
