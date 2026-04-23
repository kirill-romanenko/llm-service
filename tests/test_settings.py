from pathlib import Path

from src.settings.app_settings import AppSettings


def test_settings_load_from_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=Custom App",
                "API_PORT=9000",
                "SQLITE_PATH=./tmp.db",
                "CHAT_USE_OLLAMA=true",
                "EMBEDDINGS_USE_OLLAMA=false",
                "QDRANT_PATH=./qdrant",
                "CHUNK_SIZE_TOKENS=256",
            ]
        ),
        encoding="utf-8",
    )

    settings = AppSettings(_env_file=env_file)

    assert settings.app_name == "Custom App"
    assert settings.api_port == 9000
    assert settings.sqlite_path == Path("./tmp.db")
    assert settings.qdrant_path == Path("./qdrant")
    assert settings.chat_use_ollama is True
    assert settings.embeddings_use_ollama is False
    assert settings.chunk_size_tokens == 256
