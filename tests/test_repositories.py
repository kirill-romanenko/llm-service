from langchain_core.messages import AIMessage

from src.application.services.chat_service import ChatService
from src.domain.entities.chat import ChatMessage
from src.domain.entities.document import DocumentChunk, NewsDocument
from src.infrastructure.db.chat_message_repository import ChatMessageRepository
from src.infrastructure.db.chat_repository import ChatRepository
from src.infrastructure.db.document_chunk_repository import DocumentChunkRepository
from src.infrastructure.db.document_repository import DocumentRepository
from src.infrastructure.db.sqlite import SQLiteDatabase


class StubGraph:
    def invoke(self, state):
        return {**state, "final_answer": "stub answer", "messages": [*state["messages"], AIMessage(content="stub answer")]}


def test_sqlite_repositories_roundtrip(tmp_path) -> None:
    db = SQLiteDatabase(tmp_path / "app.db")
    db.initialize()

    documents = DocumentRepository(db)
    inserted = documents.insert_many(
        [
            NewsDocument(source_doc_id="1", text="doc 1", text_hash="hash-1"),
            NewsDocument(source_doc_id="2", text="doc 2", text_hash="hash-2"),
        ]
    )
    assert [doc.document_id for doc in documents.list_all()] == [1, 2]
    assert documents.existing_hashes(["hash-1", "missing"]) == {"hash-1"}

    chunk_repo = DocumentChunkRepository(db)
    chunk_repo.insert_many(
        [
            DocumentChunk(
                chunk_id="chunk-1",
                document_id=inserted[0].document_id or 0,
                source_doc_id="1",
                chunk_index=0,
                chunk_text="doc 1",
                chunk_hash="chunk-hash-1",
                text_hash="hash-1",
            )
        ]
    )
    assert len(chunk_repo.list_all()) == 1

    chats = ChatRepository(db)
    chat = chats.create()
    assert chats.exists(chat.id) is True

    messages = ChatMessageRepository(db)
    stored = messages.add(ChatMessage(chat_id=chat.id, role="user", content="hello"))
    assert stored.id is not None
    assert messages.list_by_chat(chat.id)[0].content == "hello"


def test_chat_repository_lists_recent_chats_first(tmp_path) -> None:
    db = SQLiteDatabase(tmp_path / "app.db")
    db.initialize()
    chats = ChatRepository(db)

    first = chats.create()
    second = chats.create()

    chats.touch(first.id)

    ordered_ids = [chat.id for chat in chats.list_all()]

    assert ordered_ids[0] == first.id
    assert ordered_ids[1] == second.id


def test_chat_service_returns_gradio_history_and_chat_labels(tmp_path) -> None:
    db = SQLiteDatabase(tmp_path / "app.db")
    db.initialize()
    chat_repository = ChatRepository(db)
    message_repository = ChatMessageRepository(db)
    service = ChatService(
        graph=StubGraph(),
        chat_repository=chat_repository,
        chat_message_repository=message_repository,
    )

    old_chat_id = service.create_chat()
    message_repository.add(ChatMessage(chat_id=old_chat_id, role="user", content="first question about markets"))
    message_repository.add(ChatMessage(chat_id=old_chat_id, role="assistant", content="first answer"))

    new_chat_id = service.create_chat()
    message_repository.add(ChatMessage(chat_id=new_chat_id, role="user", content="second question"))
    message_repository.add(ChatMessage(chat_id=new_chat_id, role="assistant", content="second answer"))
    chat_repository.touch(old_chat_id)

    history = service.get_chat_history(old_chat_id)
    chats = service.list_chats()

    assert history == [
        {"role": "user", "content": "first question about markets"},
        {"role": "assistant", "content": "first answer"},
    ]
    assert chats[0]["chat_id"] == old_chat_id
    assert "first question about markets" in str(chats[0]["label"])
    assert "[" in str(chats[0]["label"])
