from __future__ import annotations

import logging

from pydantic import BaseModel, Field, PrivateAttr
from langchain.tools import BaseTool

from src.infrastructure.db.document_repository import DocumentRepository
from src.infrastructure.qdrant.repository import QdrantHybridSearchRepository
from src.settings.app_settings import get_settings


logger = logging.getLogger(__name__)


class HybridSearchInput(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1)


class HybridSearchTool(BaseTool):
    name: str = "hybrid_news_search"
    description: str = (
        "Search the news document database for the most relevant source documents using hybrid chunk retrieval."
    )
    args_schema: type[BaseModel] = HybridSearchInput
    _document_repository = PrivateAttr()
    _qdrant_repository = PrivateAttr()

    def __init__(
        self,
        *,
        document_repository: DocumentRepository,
        qdrant_repository: QdrantHybridSearchRepository,
    ) -> None:
        super().__init__()
        self._document_repository = document_repository
        self._qdrant_repository = qdrant_repository

    def _run(self, query: str, top_k: int | None = None) -> list[dict]:
        settings = get_settings()
        k = top_k or settings.top_k
        logger.info("Hybrid search tool invoked: top_k=%s query_length=%s", k, len(query))
        chunk_results = self._qdrant_repository.similarity_search_with_score(query=query, k=max(k * 3, k))
        best_by_document: dict[int, dict] = {}
        for doc, score in chunk_results:
            metadata = doc.metadata
            document_id = int(metadata["document_id"])
            current = best_by_document.get(document_id)
            if current is None or score > current["score"]:
                best_by_document[document_id] = {
                    "document_id": document_id,
                    "source_doc_id": str(metadata["source_doc_id"]),
                    "score": float(score),
                    "best_chunk_text": doc.page_content,
                    "best_chunk_index": int(metadata["chunk_index"]),
                }

        raw_documents = {
            doc.document_id: doc
            for doc in self._document_repository.get_by_ids(best_by_document.keys())
            if doc.document_id is not None
        }
        results = []
        for document_id, data in sorted(best_by_document.items(), key=lambda item: item[1]["score"], reverse=True)[:k]:
            raw = raw_documents.get(document_id)
            if raw is None:
                continue
            results.append(
                {
                    "document_id": document_id,
                    "source_doc_id": data["source_doc_id"],
                    "text": raw.text,
                    "score": data["score"],
                    "best_chunk_text": data["best_chunk_text"],
                    "best_chunk_index": data["best_chunk_index"],
                }
            )
        logger.info("Hybrid search tool completed: chunk_hits=%s document_hits=%s", len(chunk_results), len(results))
        return results

    async def _arun(self, query: str, top_k: int | None = None) -> list[dict]:
        return self._run(query=query, top_k=top_k)
