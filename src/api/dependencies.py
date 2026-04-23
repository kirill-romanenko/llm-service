from __future__ import annotations

from dataclasses import dataclass
import logging

from src.application.agents import ModerationAgent, RagAgent, WriterAgent
from src.application.ingestion import IngestionPipeline
from src.application.llm import get_chat_model, get_embeddings_model
from src.application.services.chat_service import ChatService
from src.application.services.prompts import PromptLoader
from src.application.tools import HybridSearchTool
from src.application.workflows import build_graph
from src.infrastructure.db.chat_message_repository import ChatMessageRepository
from src.infrastructure.db.chat_repository import ChatRepository
from src.infrastructure.db.document_chunk_repository import DocumentChunkRepository
from src.infrastructure.db.document_repository import DocumentRepository
from src.infrastructure.db.sqlite import SQLiteDatabase
from src.infrastructure.qdrant import QdrantHybridSearchRepository
from src.settings import get_settings


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Container:
    db: SQLiteDatabase
    chat_service: ChatService
    ingestion_pipeline: IngestionPipeline
    qdrant_repository: QdrantHybridSearchRepository


def create_container() -> Container:
    settings = get_settings()
    logger.info("Creating application container")
    db = SQLiteDatabase(settings.sqlite_path)
    db.initialize()
    logger.info("SQLite initialized at path=%s", settings.sqlite_path)

    prompt_loader = PromptLoader(settings.prompts_path)
    document_repository = DocumentRepository(db)
    qdrant_repository = QdrantHybridSearchRepository(embeddings=get_embeddings_model())
    hybrid_tool = HybridSearchTool(
        document_repository=document_repository,
        qdrant_repository=qdrant_repository,
    )
    llm = get_chat_model()
    moderation_agent = ModerationAgent(llm=llm, prompt_loader=prompt_loader)
    rag_agent = RagAgent(llm=llm, tools=[hybrid_tool], prompt_loader=prompt_loader)
    writer_agent = WriterAgent(llm=llm, prompt_loader=prompt_loader)
    graph = build_graph(
        moderation_agent=moderation_agent,
        rag_agent=rag_agent,
        writer_agent=writer_agent,
        tools=[hybrid_tool],
    )
    logger.info("Application container created successfully")

    return Container(
        db=db,
        chat_service=ChatService(
            graph=graph,
            chat_repository=ChatRepository(db),
            chat_message_repository=ChatMessageRepository(db),
        ),
        ingestion_pipeline=IngestionPipeline(
            document_repository=document_repository,
            document_chunk_repository=DocumentChunkRepository(db),
            qdrant_repository=qdrant_repository,
        ),
        qdrant_repository=qdrant_repository,
    )
