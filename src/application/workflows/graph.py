from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.application.agents.moderation import ModerationAgent
from src.application.agents.rag import RagAgent
from src.application.agents.writer import WriterAgent
from src.application.models.agent_state import AgentState


def _is_relevant(state: AgentState) -> bool:
    return state["moderation_result"].is_relevant


def _needs_tool(state: AgentState) -> bool:
    last_message = state["messages"][-1]
    return isinstance(last_message, AIMessage) and bool(getattr(last_message, "tool_calls", None))


def build_graph(*, moderation_agent: ModerationAgent, rag_agent: RagAgent, writer_agent: WriterAgent, tools: list):
    graph = StateGraph(AgentState)
    graph.add_node("moderation", moderation_agent)
    graph.add_node("rag", rag_agent)
    graph.add_node("tools", ToolNode(tools=tools))
    graph.add_node("writer", writer_agent)

    graph.add_edge(START, "moderation")
    graph.add_conditional_edges("moderation", _is_relevant, {True: "rag", False: END})
    graph.add_conditional_edges("rag", _needs_tool, {True: "tools", False: "writer"})
    graph.add_edge("tools", "rag")
    graph.add_edge("writer", END)
    return graph.compile()
