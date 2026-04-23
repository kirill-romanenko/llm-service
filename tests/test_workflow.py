import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.application.models.outputs import ModerationResult
from src.application.workflows.graph import build_graph
from src.domain.entities.document import RetrievedDocument


class RelevantModerationAgent:
    def __call__(self, state):
        updated = dict(state)
        updated["moderation_result"] = ModerationResult(is_relevant=True, reason="ok")
        return updated


class IrrelevantModerationAgent:
    def __call__(self, state):
        updated = dict(state)
        updated["moderation_result"] = ModerationResult(is_relevant=False, reason="not related")
        updated["final_answer"] = "blocked"
        return updated


class StubRagAgent:
    def __call__(self, state):
        updated = dict(state)
        last = state["messages"][-1]
        if isinstance(last, ToolMessage):
            updated["retrieved_documents"] = [
                RetrievedDocument(
                    document_id=1,
                    source_doc_id="1",
                    text="doc",
                    score=0.7,
                    best_chunk_text="chunk",
                    best_chunk_index=0,
                )
            ]
            updated["messages"] = [*state["messages"], AIMessage(content="done")]
        else:
            updated["messages"] = [
                *state["messages"],
                AIMessage(
                    content="",
                    tool_calls=[{"name": "hybrid_news_search", "args": {"query": "query"}, "id": "1"}],
                ),
            ]
        return updated


class StubWriterAgent:
    def __call__(self, state):
        updated = dict(state)
        updated["final_answer"] = "answer"
        return updated


@tool
def hybrid_news_search(query: str):
    """Search documents."""
    return json.dumps(
        [
            {
                "document_id": 1,
                "source_doc_id": "1",
                "text": "doc",
                "score": 0.7,
                "best_chunk_text": "chunk",
                "best_chunk_index": 0,
            }
        ]
    )


def test_workflow_routes_irrelevant_queries_to_end():
    graph = build_graph(
        moderation_agent=IrrelevantModerationAgent(),
        rag_agent=StubRagAgent(),
        writer_agent=StubWriterAgent(),
        tools=[hybrid_news_search],
    )

    result = graph.invoke({"messages": [HumanMessage(content="hi")], "chat_id": 1, "user_query": "hi"})

    assert result["final_answer"] == "blocked"


def test_workflow_routes_relevant_queries_through_tools():
    graph = build_graph(
        moderation_agent=RelevantModerationAgent(),
        rag_agent=StubRagAgent(),
        writer_agent=StubWriterAgent(),
        tools=[hybrid_news_search],
    )

    result = graph.invoke({"messages": [HumanMessage(content="hi")], "chat_id": 1, "user_query": "hi"})

    assert result["final_answer"] == "answer"
    assert result["retrieved_documents"][0].document_id == 1
