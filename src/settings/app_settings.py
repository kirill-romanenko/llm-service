from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="News RAG Service", alias="APP_NAME")
    environment: str = Field(default="development", alias="ENVIRONMENT")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    gradio_path: str = Field(default="/gradio", alias="GRADIO_PATH")

    sqlite_path: Path = Field(default=Path("./data/app.db"), alias="SQLITE_PATH")
    qdrant_path: Path = Field(default=Path("./data/qdrant"), alias="QDRANT_PATH")
    raw_documents_csv: Path = Field(default=Path("./data/news_text.csv"), alias="RAW_DOCUMENTS_CSV")

    qdrant_collection: str = Field(default="news_documents", alias="QDRANT_COLLECTION")
    qdrant_dense_vector_name: str = Field(default="dense", alias="QDRANT_DENSE_VECTOR_NAME")
    qdrant_sparse_vector_name: str = Field(default="sparse", alias="QDRANT_SPARSE_VECTOR_NAME")
    qdrant_sparse_model: str = Field(default="Qdrant/bm25", alias="QDRANT_SPARSE_MODEL")

    top_k: int = Field(default=5, alias="TOP_K")
    similarity_threshold: float = Field(default=0.0, alias="SIMILARITY_THRESHOLD")
    chunk_size_tokens: int = Field(default=512, alias="CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=100, alias="CHUNK_OVERLAP_TOKENS")
    tiktoken_encoding: str = Field(default="cl100k_base", alias="TIKTOKEN_ENCODING")

    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    chat_use_ollama: bool = Field(default=False, alias="CHAT_USE_OLLAMA")
    embeddings_use_ollama: bool = Field(default=False, alias="EMBEDDINGS_USE_OLLAMA")

    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL")
    openrouter_chat_model: str = Field(default="openai/gpt-4o-mini", alias="OPENROUTER_CHAT_MODEL")
    openrouter_embedding_model: str = Field(default="text-embedding-3-small", alias="OPENROUTER_EMBEDDING_MODEL")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_chat_model: str = Field(default="llama3.1:8b", alias="OLLAMA_CHAT_MODEL")
    ollama_embedding_model: str = Field(default="nomic-embed-text", alias="OLLAMA_EMBEDDING_MODEL")

    prompts_path: Path = Field(default=Path("src/application/prompts"), alias="PROMPTS_PATH")

    @field_validator("debug", "chat_use_ollama", "embeddings_use_ollama", mode="before")
    @classmethod
    def _coerce_debug(cls, value):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on", "debug", "development"}:
                return True
            if lowered in {"0", "false", "no", "off", "release", "production"}:
                return False
        return value


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()
