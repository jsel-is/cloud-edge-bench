"""Run the MEMOIR hierarchical orchestrator HTTP server."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.environ.get("CEB_AGENT_HOST", "0.0.0.0")
    port = int(os.environ.get("CEB_MEMOIR_PORT", os.environ.get("CEB_AGENT_PORT", "9005")))
    uvicorn.run(
        "papers.memoir.server:app",
        host=host,
        port=port,
        log_level=os.environ.get("CEB_LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
