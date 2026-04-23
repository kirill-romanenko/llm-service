from pydantic import BaseModel, Field

from src.domain.entities.document import RetrievedDocument


class ChatResponse(BaseModel):
    answer: str = Field(min_length=1)
    documents: list[RetrievedDocument] = Field(default_factory=list)
