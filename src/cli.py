import argparse
import logging

from src.api.dependencies import create_container
from src.logging_utils import configure_logging
from src.settings.app_settings import get_settings


logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["ingest"])
    args = parser.parse_args()

    logger.info("CLI started with command=%s", args.command)
    container = create_container()
    if args.command == "ingest":
        logger.info("Running ingestion from csv=%s", settings.raw_documents_csv)
        result = container.ingestion_pipeline.run(settings.raw_documents_csv)
        logger.info(
            "Ingestion completed: processed_documents=%s processed_chunks=%s",
            result.processed_documents,
            result.processed_chunks,
        )
        print(f"Processed documents: {result.processed_documents}; processed chunks: {result.processed_chunks}")


if __name__ == "__main__":
    main()
