from pathlib import Path

from src.application.ingestion.pipeline import IngestionPipeline
from src.infrastructure.db.document_chunk_repository import DocumentChunkRepository
from src.infrastructure.db.document_repository import DocumentRepository
from src.infrastructure.db.sqlite import SQLiteDatabase


class FakeQdrantRepository:
    def __init__(self):
        self.documents = []
        self.ids = []

    def add_documents(self, documents, ids) -> None:
        self.documents.extend(documents)
        self.ids.extend(ids)


def test_ingestion_pipeline_reads_csv_and_is_idempotent(tmp_path: Path) -> None:
    csv_path = tmp_path / "news.csv"
    csv_path.write_text("id,text\n1,first\n2,second\n", encoding="utf-8")
    db = SQLiteDatabase(tmp_path / "app.db")
    db.initialize()
    qdrant = FakeQdrantRepository()
    pipeline = IngestionPipeline(
        document_repository=DocumentRepository(db),
        document_chunk_repository=DocumentChunkRepository(db),
        qdrant_repository=qdrant,
    )

    first = pipeline.run(csv_path)
    second = pipeline.run(csv_path)

    assert first.processed_documents == 2
    assert first.processed_chunks >= 2
    assert second.processed_documents == 0
    assert second.processed_chunks == 0
    assert len(DocumentRepository(db).list_all()) == 2
    assert len(DocumentChunkRepository(db).list_all()) >= 2
    assert len(qdrant.documents) >= 2
