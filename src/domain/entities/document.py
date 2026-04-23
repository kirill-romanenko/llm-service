from pydantic import BaseModel


class NewsDocument(BaseModel):
    document_id: int | None = None
    source_doc_id: str
    text: str
    text_hash: str


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: int
    source_doc_id: str
    chunk_index: int
    chunk_text: str
    chunk_hash: str
    text_hash: str


class RetrievedDocument(BaseModel):
    document_id: int
    source_doc_id: str
    text: str
    score: float
    best_chunk_text: str
    best_chunk_index: int
