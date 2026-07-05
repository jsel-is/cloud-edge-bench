"""Run the external Dueling DDQN controller server."""

from __future__ import annotations

import os

import uvicorn

from common.logging import configure_logging, get_logger
from telemetry.schemas.config import get_settings

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    host = os.environ.get("CEB_AGENT_HOST", "0.0.0.0")
    port = int(os.environ.get("CEB_AGENT_PORT", "9002"))

    logger.info("dueling_ddqn_agent_starting", host=host, port=port)
    uvicorn.run(
        "external_agents.dqn.server:app",
        host=host,
        port=port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
