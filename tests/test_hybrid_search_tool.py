from src.application.tools.hybrid_search import HybridSearchTool
from src.domain.entities.document import NewsDocument


class FakeQdrantRepository:
    def similarity_search_with_score(self, **kwargs):
        assert kwargs["query"] == "news"
        return [
            (
                type(
                    "Doc",
                    (),
                    {
                        "page_content": "best chunk",
                        "metadata": {"document_id": 1, "source_doc_id": "src-1", "chunk_index": 2},
                    },
                )(),
                0.9,
            )
        ]


class FakeDocumentRepository:
    def get_by_ids(self, ids):
        assert list(ids) == [1]
        return [NewsDocument(document_id=1, source_doc_id="src-1", text="full news", text_hash="h1")]


def test_hybrid_search_tool_returns_serializable_documents() -> None:
    tool = HybridSearchTool(
        document_repository=FakeDocumentRepository(),
        qdrant_repository=FakeQdrantRepository(),
    )

    result = tool._run(query="news")

    assert result == [
        {
            "document_id": 1,
            "source_doc_id": "src-1",
            "text": "full news",
            "score": 0.9,
            "best_chunk_text": "best chunk",
            "best_chunk_index": 2,
        }
    ]
