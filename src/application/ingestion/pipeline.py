from __future__ import annotations

import csv
from dataclasses import dataclass
import logging
from pathlib import Path
import uuid

from langchain_core.documents import Document

from src.application.services.text_processing import build_text_splitter, normalize_text, text_hash
from src.domain.entities.document import DocumentChunk, NewsDocument
from src.infrastructure.db.document_chunk_repository import DocumentChunkRepository
from src.infrastructure.db.document_repository import DocumentRepository
from src.infrastructure.qdrant.repository import QdrantHybridSearchRepository


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestionResult:
    processed_documents: int
    processed_chunks: int


class IngestionPipeline:
    def __init__(
        self,
        *,
        document_repository: DocumentRepository,
        document_chunk_repository: DocumentChunkRepository,
        qdrant_repository: QdrantHybridSearchRepository,
    ) -> None:
        self._document_repository = document_repository
        self._document_chunk_repository = document_chunk_repository
        self._qdrant_repository = qdrant_repository

    def run(self, csv_path: Path | str) -> IngestionResult:
        logger.info("Starting ingestion pipeline: csv_path=%s", csv_path)
        candidates = self._read_documents(csv_path)
        logger.info("Loaded ingestion candidates: count=%s", len(candidates))
        existing_hashes = self._document_repository.existing_hashes(doc.text_hash for doc in candidates)
        new_documents = [doc for doc in candidates if doc.text_hash not in existing_hashes]
        logger.info(
            "Filtered ingestion candidates: existing=%s new=%s",
            len(existing_hashes),
            len(new_documents),
        )
        inserted_documents = self._document_repository.insert_many(new_documents)
        splitter = build_text_splitter()

        vector_docs: list[Document] = []
        vector_ids: list[str] = []
        chunks: list[DocumentChunk] = []
        for document in inserted_documents:
            split_docs = splitter.create_documents([document.text])
            for chunk_index, split_doc in enumerate(split_docs):
                chunk_text = normalize_text(split_doc.page_content)
                chunk_hash_value = text_hash(f"{document.text_hash}:{chunk_index}:{chunk_text}")
                chunk = DocumentChunk(
                    chunk_id=chunk_hash_value,
                    document_id=document.document_id or 0,
                    source_doc_id=document.source_doc_id,
                    chunk_index=chunk_index,
                    chunk_text=chunk_text,
                    chunk_hash=chunk_hash_value,
                    text_hash=document.text_hash,
                )
                chunks.append(chunk)
                vector_docs.append(
                    Document(
                        page_content=chunk_text,
                        metadata={
                            "document_id": chunk.document_id,
                            "source_doc_id": chunk.source_doc_id,
                            "chunk_index": chunk.chunk_index,
                            "text_hash": chunk.text_hash,
                            "chunk_hash": chunk.chunk_hash,
                        },
                    )
                )
                vector_ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)))

        self._document_chunk_repository.insert_many(chunks)
        self._qdrant_repository.add_documents(vector_docs, vector_ids)
        logger.info(
            "Ingestion pipeline finished: processed_documents=%s processed_chunks=%s",
            len(inserted_documents),
            len(chunks),
        )
        return IngestionResult(
            processed_documents=len(inserted_documents),
            processed_chunks=len(chunks),
        )

    @staticmethod
    def _read_documents(csv_path: Path | str) -> list[NewsDocument]:
        logger.info("Reading documents from csv: path=%s", csv_path)
        with Path(csv_path).open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            documents: list[NewsDocument] = []
            for row in reader:
                normalized = normalize_text(row["text"])
                documents.append(
                    NewsDocument(
                        source_doc_id=str(row["id"]),
                        text=normalized,
                        text_hash=text_hash(normalized),
                    )
                )
            logger.info("Finished reading csv: path=%s rows=%s", csv_path, len(documents))
            return documents
