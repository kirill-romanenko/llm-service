from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from src.application.agents.moderation import ModerationAgent
from src.application.agents.writer import WriterAgent
from src.application.services.prompts import PromptLoader
from src.domain.entities.document import RetrievedDocument


class RecordingLLM:
    def __init__(self, result):
        self.result = result
        self.invocations = []

    def invoke(self, messages):
        self.invocations.append(messages)
        return self.result


def test_moderation_agent_stores_structured_output(tmp_path: Path) -> None:
    (tmp_path / "moderation.txt").write_text("moderation instructions", encoding="utf-8")
    llm = RecordingLLM(AIMessage(content='{"is_relevant": true, "reason": "ok"}'))
    agent = ModerationAgent(
        llm=llm,
        prompt_loader=PromptLoader(tmp_path),
    )

    result = agent(
        {
            "messages": [HumanMessage(content="query")],
            "chat_id": 1,
            "user_query": "query",
        }
    )

    assert result["moderation_result"].is_relevant is True
    assert result["moderation_result"].reason == "ok"
    sent_prompt = llm.invocations[0]
    assert "moderation instructions" in sent_prompt
    assert "Current user query:\nquery" in sent_prompt
    assert "Conversation history:\nHUMAN: query" in sent_prompt
    assert "JSON" in sent_prompt


def test_writer_agent_generates_final_answer(tmp_path: Path) -> None:
    (tmp_path / "writer.txt").write_text("writer instructions", encoding="utf-8")
    llm = RecordingLLM(AIMessage(content='{"answer": "final"}'))
    agent = WriterAgent(
        llm=llm,
        prompt_loader=PromptLoader(tmp_path),
    )

    result = agent(
        {
            "messages": [],
            "chat_id": 1,
            "user_query": "query",
            "retrieved_documents": [
                RetrievedDocument(
                    document_id=1,
                    source_doc_id="1",
                    text="doc",
                    score=0.8,
                    best_chunk_text="chunk",
                    best_chunk_index=0,
                )
            ],
        }
    )

    assert result["final_answer"] == "final"
    sent_prompt = llm.invocations[0]
    assert "writer instructions" in sent_prompt
    assert '"question": "query"' in sent_prompt
    assert '"documents"' in sent_prompt
    assert '"text": "doc"' in sent_prompt
    assert "JSON" in sent_prompt
