from __future__ import annotations

import gradio as gr

from src.application.services.chat_service import ChatService


ChatHistory = list[dict[str, str]]
ChatChoice = tuple[str, int]


def gradio_chat_handler(
    message: str,
    chat_id: int | str | None,
    chat_service: ChatService,
):
    active_chat_id = int(chat_id) if chat_id not in (None, "") else None
    if active_chat_id is None:
        active_chat_id = chat_service.create_chat()

    response = chat_service.ask(chat_id=active_chat_id, query=message)
    history = chat_service.get_chat_history(active_chat_id)
    chat_list = _build_chat_list_update(chat_service, active_chat_id)
    docs = [doc.model_dump(mode="json") for doc in response.documents]
    return history, active_chat_id, docs, chat_list


def start_new_chat(chat_service: ChatService):
    chat_list = _build_chat_list_update(chat_service, None)
    return [], None, [], chat_list


def select_chat(chat_id: int | str | None, chat_service: ChatService):
    if chat_id in (None, ""):
        return [], None, [], _build_chat_list_update(chat_service, None)

    active_chat_id = int(chat_id)
    history = chat_service.get_chat_history(active_chat_id)
    chat_list = _build_chat_list_update(chat_service, active_chat_id)
    return history, active_chat_id, [], chat_list


def build_gradio_app(chat_service: ChatService) -> gr.Blocks:
    initial_choices = _chat_choices(chat_service)

    with gr.Blocks(title="News RAG") as demo:
        gr.Markdown("# News RAG")
        current_chat_id = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=1, min_width=240):
                new_chat = gr.Button("New chat", variant="primary")
                chat_list = gr.Radio(
                    label="Past chats",
                    choices=initial_choices,
                    value=None,
                )
            with gr.Column(scale=3):
                docs = gr.JSON(label="Relevant documents")
                chat = gr.Chatbot(label="Dialogue")
                msg = gr.Textbox(label="Question")

        new_chat.click(
            fn=lambda: start_new_chat(chat_service),
            outputs=[chat, current_chat_id, docs, chat_list],
        )

        chat_list.change(
            fn=lambda selected_chat_id: select_chat(selected_chat_id, chat_service),
            inputs=[chat_list],
            outputs=[chat, current_chat_id, docs, chat_list],
        )

        msg.submit(
            fn=lambda message, cid: gradio_chat_handler(message, cid, chat_service),
            inputs=[msg, current_chat_id],
            outputs=[chat, current_chat_id, docs, chat_list],
        ).then(lambda: "", outputs=[msg])

    return demo


def _chat_choices(chat_service: ChatService) -> list[ChatChoice]:
    return [(chat["label"], int(chat["chat_id"])) for chat in chat_service.list_chats()]


def _build_chat_list_update(chat_service: ChatService, selected_chat_id: int | None) -> gr.Radio:
    return gr.Radio(
        choices=_chat_choices(chat_service),
        value=selected_chat_id,
        label="Past chats",
    )
