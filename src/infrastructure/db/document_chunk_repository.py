from __future__ import annotations

from src.domain.entities.document import DocumentChunk


class DocumentChunkRepository:
    def __init__(self, db) -> None:
        self.db = db

    def insert_many(self, chunks: list[DocumentChunk]) -> None:
        with self.db.connection() as conn:
            conn.executemany(
                """
                INSERT INTO document_chunks(
                    chunk_id,
                    document_id,
                    source_doc_id,
                    chunk_index,
                    chunk_text,
                    chunk_hash,
                    text_hash
                )
                VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.source_doc_id,
                        chunk.chunk_index,
                        chunk.chunk_text,
                        chunk.chunk_hash,
                        chunk.text_hash,
                    )
                    for chunk in chunks
                ],
            )
            conn.commit()

    def list_all(self) -> list[DocumentChunk]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, document_id, source_doc_id, chunk_index, chunk_text, chunk_hash, text_hash
                FROM document_chunks
                ORDER BY document_id, chunk_index
                """
            ).fetchall()
        return [
            DocumentChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                source_doc_id=row["source_doc_id"],
                chunk_index=row["chunk_index"],
                chunk_text=row["chunk_text"],
                chunk_hash=row["chunk_hash"],
                text_hash=row["text_hash"],
            )
            for row in rows
        ]
