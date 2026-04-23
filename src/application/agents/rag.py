from __future__ import annotations

import json

from langchain_core.messages import SystemMessage, ToolMessage

from src.application.models.agent_state import AgentState
from src.application.models.outputs import RagDecision
from src.application.services.prompts import PromptLoader
from src.domain.entities.document import RetrievedDocument


class RagAgent:
    def __init__(self, *, llm, tools: list, prompt_loader: PromptLoader) -> None:
        self._llm = llm.bind_tools(tools)
        self._prompt = prompt_loader.load("rag")

    def __call__(self, state: AgentState) -> AgentState:
        updated = dict(state)
        last_message = state["messages"][-1]
        if isinstance(last_message, ToolMessage) and last_message.name == "hybrid_news_search":
            payload = json.loads(last_message.content)
            updated["retrieved_documents"] = [RetrievedDocument.model_validate(item) for item in payload]
            updated["rag_agent_result"] = RagDecision(
                use_search=False,
                search_query=state["user_query"],
                rationale="Relevant documents were retrieved from the tool output.",
            )

        ai_message = self._llm.invoke([SystemMessage(content=self._prompt), *state["messages"]])
        if getattr(ai_message, "tool_calls", None):
            tool_call = ai_message.tool_calls[0]
            updated["rag_agent_result"] = RagDecision(
                use_search=True,
                search_query=tool_call["args"]["query"],
                rationale="RAG agent requested hybrid search.",
            )
        updated["messages"] = [*state["messages"], ai_message]
        return updated
