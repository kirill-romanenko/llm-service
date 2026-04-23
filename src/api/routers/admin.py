from fastapi import APIRouter, Request
import logging
from pydantic import BaseModel

from src.settings import get_settings

router = APIRouter(prefix="/admin", tags=["admin"])
logger = logging.getLogger(__name__)


class IngestionResponse(BaseModel):
    processed_documents: int
    processed_chunks: int


@router.post("/ingestion/run", response_model=IngestionResponse)
def run_ingestion(request: Request) -> IngestionResponse:
    logger.info("Admin ingestion requested")
    result = request.app.state.container.ingestion_pipeline.run(get_settings().raw_documents_csv)
    logger.info(
        "Admin ingestion finished: processed_documents=%s processed_chunks=%s",
        result.processed_documents,
        result.processed_chunks,
    )
    return IngestionResponse(
        processed_documents=result.processed_documents,
        processed_chunks=result.processed_chunks,
    )
