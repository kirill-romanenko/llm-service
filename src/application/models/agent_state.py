from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.application.models.outputs import ModerationResult, RagDecision, WriterResult
from src.domain.entities.document import RetrievedDocument


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    chat_id: int
    user_query: str
    moderation_result: NotRequired[ModerationResult]
    rag_agent_result: NotRequired[RagDecision]
    retrieved_documents: NotRequired[list[RetrievedDocument]]
    final_answer: NotRequired[str]
    writer_result: NotRequired[WriterResult]
