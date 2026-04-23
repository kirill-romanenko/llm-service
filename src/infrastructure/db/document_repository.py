from __future__ import annotations

from collections.abc import Iterable

from src.domain.entities.document import NewsDocument


class DocumentRepository:
    def __init__(self, db) -> None:
        self.db = db

    def existing_hashes(self, hashes: Iterable[str]) -> set[str]:
        hashes = list(hashes)
        if not hashes:
            return set()
        placeholders = ", ".join("?" for _ in hashes)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT text_hash FROM documents_raw WHERE text_hash IN ({placeholders})",
                tuple(hashes),
            ).fetchall()
        return {row["text_hash"] for row in rows}

    def insert_many(self, documents: list[NewsDocument]) -> list[NewsDocument]:
        created: list[NewsDocument] = []
        with self.db.connection() as conn:
            for doc in documents:
                cursor = conn.execute(
                    """
                    INSERT INTO documents_raw(source_doc_id, text, text_hash)
                    VALUES(?, ?, ?)
                    """,
                    (doc.source_doc_id, doc.text, doc.text_hash),
                )
                created.append(
                    NewsDocument(
                        document_id=cursor.lastrowid,
                        source_doc_id=doc.source_doc_id,
                        text=doc.text,
                        text_hash=doc.text_hash,
                    )
                )
            conn.commit()
        return created

    def list_all(self) -> list[NewsDocument]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT document_id, source_doc_id, text, text_hash
                FROM documents_raw
                ORDER BY document_id
                """,
            ).fetchall()
        return [
            NewsDocument(
                document_id=row["document_id"],
                source_doc_id=row["source_doc_id"],
                text=row["text"],
                text_hash=row["text_hash"],
            )
            for row in rows
        ]

    def get_by_ids(self, document_ids: Iterable[int]) -> list[NewsDocument]:
        document_ids = list(document_ids)
        if not document_ids:
            return []
        placeholders = ", ".join("?" for _ in document_ids)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT document_id, source_doc_id, text, text_hash
                FROM documents_raw
                WHERE document_id IN ({placeholders})
                ORDER BY document_id
                """,
                tuple(document_ids),
            ).fetchall()
        return [
            NewsDocument(
                document_id=row["document_id"],
                source_doc_id=row["source_doc_id"],
                text=row["text"],
                text_hash=row["text_hash"],
            )
            for row in rows
        ]
