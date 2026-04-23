import json

from langchain_core.messages import AIMessage

from src.application.models.agent_state import AgentState
from src.application.models.outputs import WriterResult
from src.application.services.prompts import PromptLoader
from src.application.services.structured_output import invoke_structured_output


class WriterAgent:
    def __init__(self, *, llm, prompt_loader: PromptLoader) -> None:
        self._llm = llm
        self._prompt = prompt_loader.load("writer")

    def __call__(self, state: AgentState) -> AgentState:
        documents = [document.model_dump() for document in state.get("retrieved_documents", [])]
        result = invoke_structured_output(
            llm=self._llm,
            prompt_text=self._prompt,
            query=json.dumps(
                {"question": state["user_query"], "documents": documents},
                ensure_ascii=False,
                indent=2,
            ),
            schema=WriterResult,
        )
        updated = dict(state)
        updated["writer_result"] = result
        updated["final_answer"] = result.answer
        updated["messages"] = [*state["messages"], AIMessage(content=result.answer)]
        return updated
