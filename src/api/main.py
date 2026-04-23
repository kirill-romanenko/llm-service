from fastapi import FastAPI
import gradio as gr
import logging

from src.api.dependencies import create_container
from src.api.routers.admin import router as admin_router
from src.api.routers.chats import router as chats_router
from src.api.routers.health import router as health_router
from src.application.ui import build_gradio_app
from src.settings import get_settings


logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    logger.info("Creating FastAPI application")
    app = FastAPI(title=settings.app_name)
    container = create_container()
    app.state.container = container

    app.include_router(health_router)
    app.include_router(chats_router)
    app.include_router(admin_router)

    gradio_app = build_gradio_app(container.chat_service)
    app = gr.mount_gradio_app(app, gradio_app, path=settings.gradio_path)
    logger.info("Application initialized successfully with gradio_path=%s", settings.gradio_path)
    return app
