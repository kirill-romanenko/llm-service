from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client import models as qmodels

from src.settings.app_settings import get_settings

logger = logging.getLogger(__name__)


class QdrantHybridSearchRepository:
    def __init__(self, *, embeddings, client: QdrantClient | None = None) -> None:
        settings = get_settings()
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.embeddings = embeddings
        self.client = client or QdrantClient(path=str(settings.qdrant_path))
        self.sparse_embeddings = FastEmbedSparse(
            model_name=settings.qdrant_sparse_model
        )
        self._vector_store: QdrantVectorStore | None = None
        logger.info(
            "Initialized Qdrant repository: path=%s collection=%s sparse_model=%s",
            settings.qdrant_path,
            settings.qdrant_collection,
            settings.qdrant_sparse_model,
        )

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.settings.qdrant_collection):
            logger.info(
                "Qdrant collection already exists: collection=%s",
                self.settings.qdrant_collection,
            )
            return
        vector_size = len(self.embeddings.embed_query("dimension probe"))
        logger.info(
            "Creating Qdrant collection: collection=%s vector_size=%s",
            self.settings.qdrant_collection,
            vector_size,
        )
        self.client.create_collection(
            collection_name=self.settings.qdrant_collection,
            vectors_config={
                self.settings.qdrant_dense_vector_name: qmodels.VectorParams(
                    size=vector_size,
                    distance=qmodels.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                self.settings.qdrant_sparse_vector_name: qmodels.SparseVectorParams()
            },
        )

    def get_vector_store(self) -> QdrantVectorStore:
        if self._vector_store is not None:
            return self._vector_store
        self._ensure_collection()
        logger.info(
            "Creating QdrantVectorStore adapter: collection=%s",
            self.settings.qdrant_collection,
        )
        self._vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.settings.qdrant_collection,
            embedding=self.embeddings,
            sparse_embedding=self.sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name=self.settings.qdrant_dense_vector_name,
            sparse_vector_name=self.settings.qdrant_sparse_vector_name,
        )
        return self._vector_store

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        if not documents:
            logger.info(
                "Skipping Qdrant add_documents because no documents were provided"
            )
            return
        logger.info("Adding documents to Qdrant: count=%s", len(documents))
        self.get_vector_store().add_documents(documents=documents, ids=ids)

    def similarity_search_with_score(
        self, *, query: str, k: int
    ) -> list[tuple[Document, float]]:
        logger.info(
            "Running hybrid similarity search: k=%s query_length=%s", k, len(query)
        )
        results = self.get_vector_store().similarity_search_with_score(query=query, k=k)
        logger.info("Hybrid similarity search completed: result_count=%s", len(results))
        return results
