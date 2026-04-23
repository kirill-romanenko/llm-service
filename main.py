import uvicorn

from src.api.main import create_app
from src.logging_utils import configure_logging
from src.settings.app_settings import get_settings


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run(
        create_app(),
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    main()
