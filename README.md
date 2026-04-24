# LLM service

Проект строит RAG-пайплайн: загружает новости из CSV, режет тексты на чанки, сохраняет документы в SQLite, индексирует чанки в локальном Qdrant-хранилище и отвечает на вопросы через LLM с поиском по базе новостей.

В качестве источника данных используется датасет русских новостей из проекта [RussianNLP/DRAGON](https://github.com/RussianNLP/DRAGON), а именно `hist-rag-bench-private-texts`.

## Возможности

- Чат с LLM по базе новостей через REST API и Gradio UI.
- RAG workflow на LangGraph: moderation -> retrieval/tool call -> writer.
- Гибридный поиск по новостным чанкам через Qdrant и sparse BM25-модель.
- Сохранение чатов и сообщений в SQLite.
- Одноразовый ingestion pipeline для загрузки/переиндексации данных.
- Поддержка OpenRouter/OpenAI-compatible API и Ollama через настройки `.env`.
- Healthcheck и admin endpoint для запуска ingestion из API.

## Технологии

- Python 3.12
- FastAPI + Uvicorn
- Gradio
- LangChain + LangGraph
- Qdrant local mode через `QDRANT_PATH`
- SQLite
- FastEmbed sparse embeddings
- uv для зависимостей и запуска
- Docker Compose для контейнерного запуска

## Настройка

Создание `.env` на основе примера:

```bash
cp .env.example .env
```

Основные параметры:

- `RAW_DOCUMENTS_CSV` - путь к CSV с новостями.
- `SQLITE_PATH` - путь к SQLite базе.
- `QDRANT_PATH` - путь к локальному файловому хранилищу Qdrant.
- `OPENROUTER_API_KEY`, `OPENROUTER_CHAT_MODEL`, `OPENROUTER_EMBEDDING_MODEL` - настройки внешней LLM/embeddings.
- `CHAT_USE_OLLAMA`, `EMBEDDINGS_USE_OLLAMA`, `OLLAMA_*` - настройки Ollama, если используются локальные модели.

## Запуск без Docker

Установка зависимостей:

```bash
uv sync --frozen
```

Запуск ingestion pipeline, когда нужно загрузить или обновить индекс:

```bash
uv run llm-service-ingest ingest
```

Запуск основного сервиса:

```bash
uv run llm-service
```

После запуска:

- API: `http://localhost:8000`
- Gradio UI: `http://localhost:8000/gradio`
- healthcheck: `GET /health`
- создать чат: `POST /chats`
- отправить сообщение: `POST /chats/{chat_id}/messages`
- запустить ingestion через API: `POST /admin/ingestion/run`

## Запуск с Docker

Сборка и запуск основного сервиса:

```bash
docker compose up -d --build app
```

Запуск ingestion pipeline одноразовым контейнером:

```bash
docker compose run --rm ingest
```

Остановка сервиса:

```bash
docker compose down
```

`app` работает постоянно, а `ingest` завершается после обработки `RAW_DOCUMENTS_CSV`. Оба контейнера используют общий mount `./data:/app/data`, поэтому SQLite и локальный Qdrant читаются из путей `SQLITE_PATH` и `QDRANT_PATH`.

## Тесты

```bash
uv run pytest
```
