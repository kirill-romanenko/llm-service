from langchain_core.messages import AIMessage

from src.application.models.agent_state import AgentState
from src.application.models.outputs import ModerationResult
from src.application.services.prompts import PromptLoader
from src.application.services.structured_output import invoke_structured_output


class ModerationAgent:
    def __init__(self, *, llm, prompt_loader: PromptLoader) -> None:
        self._llm = llm
        self._prompt = prompt_loader.load("moderation")

    def __call__(self, state: AgentState) -> AgentState:
        result = invoke_structured_output(
            llm=self._llm,
            prompt_text=self._prompt,
            query=_build_moderation_query(state),
            schema=ModerationResult,
        )
        updated = dict(state)
        updated["moderation_result"] = result
        if not result.is_relevant:
            updated["final_answer"] = (
                f"Запрос отклонен guardrail-агентом: {result.reason}"
            )
            updated["messages"] = [
                *state["messages"],
                AIMessage(content=updated["final_answer"]),
            ]
        return updated


def _build_moderation_query(state: AgentState) -> str:
    history = []
    for message in state["messages"]:
        message_type = message.type.upper()
        history.append(f"{message_type}: {message.content}")
    conversation_history = "\n".join(history)

    return (
        f"Current user query:\n{state['user_query']}\n\n"
        "Conversation history:\n"
        f"{conversation_history}"
    )
