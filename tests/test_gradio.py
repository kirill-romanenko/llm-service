from src.application.ui.gradio_app import gradio_chat_handler, select_chat, start_new_chat
from src.domain.entities.document import RetrievedDocument
from src.domain.entities.response import ChatResponse


class FakeChatService:
    def __init__(self):
        self.created = 0
        self.ask_calls: list[tuple[int, str]] = []
        self.histories: dict[int, list[dict[str, str]]] = {}
        self.chat_labels: dict[int, str] = {}

    def create_chat(self):
        self.created += 1
        chat_id = self.created
        self.chat_labels[chat_id] = f"Chat {chat_id} [2026-04-23 18:00]"
        self.histories.setdefault(chat_id, [])
        return chat_id

    def ask(self, *, chat_id: int, query: str):
        self.ask_calls.append((chat_id, query))
        history = self.histories.setdefault(chat_id, [])
        history.extend(
            [
                {"role": "user", "content": query},
                {"role": "assistant", "content": f"answer:{query}"},
            ]
        )
        if history and self.chat_labels[chat_id].startswith("Chat "):
            self.chat_labels[chat_id] = f"{query} [2026-04-23 18:00]"
        return ChatResponse(
            answer=f"answer:{query}",
            documents=[
                RetrievedDocument(
                    document_id=1,
                    source_doc_id="1",
                    text="doc",
                    score=1.0,
                    best_chunk_text="chunk",
                    best_chunk_index=0,
                )
            ],
        )

    def get_chat_history(self, chat_id: int):
        return list(self.histories.get(chat_id, []))

    def list_chats(self):
        return [
            {"chat_id": chat_id, "label": label}
            for chat_id, label in sorted(self.chat_labels.items(), reverse=True)
        ]


def test_gradio_handler_creates_chat_once_and_returns_full_history():
    service = FakeChatService()

    history, chat_id, docs, chat_list = gradio_chat_handler("hello", None, service)
    second_history, second_chat_id, _, second_chat_list = gradio_chat_handler("again", chat_id, service)

    assert chat_id == 1
    assert second_chat_id == 1
    assert service.created == 1
    assert service.ask_calls == [(1, "hello"), (1, "again")]
    assert history[-2:] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer:hello"},
    ]
    assert second_history == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer:hello"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "answer:again"},
    ]
    assert docs[0]["document_id"] == 1
    assert chat_list.value == 1
    assert second_chat_list.value == 1


def test_start_new_chat_clears_state_and_keeps_sidebar_choices():
    service = FakeChatService()
    existing_chat_id = service.create_chat()
    service.histories[existing_chat_id] = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "answer:old"},
    ]
    service.chat_labels[existing_chat_id] = "old [2026-04-23 18:00]"

    history, chat_id, docs, chat_list = start_new_chat(service)

    assert history == []
    assert chat_id is None
    assert docs == []
    assert chat_list.value is None
    assert chat_list.choices == [("old [2026-04-23 18:00]", existing_chat_id)]


def test_select_chat_loads_history_and_clears_documents():
    service = FakeChatService()
    chat_id = service.create_chat()
    service.histories[chat_id] = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer:hello"},
    ]
    service.chat_labels[chat_id] = "hello [2026-04-23 18:00]"

    history, selected_chat_id, docs, chat_list = select_chat(chat_id, service)

    assert selected_chat_id == chat_id
    assert history == service.histories[chat_id]
    assert docs == []
    assert chat_list.value == chat_id
