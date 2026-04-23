from fastapi import APIRouter, Request
import logging

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


@router.get("/health")
def healthcheck(request: Request) -> dict:
    request.app.state.container.db.initialize()
    logger.info("Healthcheck completed successfully")
    return {"status": "ok"}
