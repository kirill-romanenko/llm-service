from pydantic import BaseModel, Field


class ModerationResult(BaseModel):
    is_relevant: bool = Field(description="Whether the user query is relevant to the news knowledge base.")
    reason: str = Field(description="Short explanation for the decision.")


class RagDecision(BaseModel):
    use_search: bool = Field(description="Whether the hybrid search tool should be called.")
    search_query: str = Field(description="Normalized query for retrieval.")
    rationale: str = Field(description="Short rationale for the decision.")


class WriterResult(BaseModel):
    answer: str = Field(description="Final response to the user grounded in the retrieved documents.")
