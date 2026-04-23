import logging

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.settings.app_settings import get_settings


logger = logging.getLogger(__name__)


def get_chat_model() -> BaseChatModel:
    settings = get_settings()
    if settings.chat_use_ollama:
        logger.info("Using Ollama chat model: model=%s base_url=%s", settings.ollama_chat_model, settings.ollama_base_url)
        return ChatOllama(
            model=settings.ollama_chat_model,
            temperature=settings.llm_temperature,
            base_url=settings.ollama_base_url,
        )
    logger.info("Using OpenRouter chat model: model=%s base_url=%s", settings.openrouter_chat_model, settings.openrouter_base_url)
    return ChatOpenAI(
        model=settings.openrouter_chat_model,
        temperature=settings.llm_temperature,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )


def get_embeddings_model() -> Embeddings:
    settings = get_settings()
    if settings.embeddings_use_ollama:
        logger.info(
            "Using Ollama embedding model: model=%s base_url=%s",
            settings.ollama_embedding_model,
            settings.ollama_base_url,
        )
        return OllamaEmbeddings(model=settings.ollama_embedding_model, base_url=settings.ollama_base_url)
    logger.info(
        "Using OpenRouter embedding model: model=%s base_url=%s",
        settings.openrouter_embedding_model,
        settings.openrouter_base_url,
    )
    return OpenAIEmbeddings(
        model=settings.openrouter_embedding_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
