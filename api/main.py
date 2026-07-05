"""FastAPI application entry point."""

from __future__ import annotations

from fastapi import FastAPI

from api.routes import (
    encode_state,
    get_state,
    get_vpa_recommendations,
    health_check,
)
from api.schemas import EncodeRequest, EncodeResponse, HealthResponse
from common.logging import configure_logging, get_logger
from telemetry.schemas.config import get_settings

logger = get_logger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title="Cloud-edge Bench API",
        description="Transformer-based state representation for cloud-edge orchestration",
        version="2.0.0",
    )

    @application.post("/encode", response_model=EncodeResponse)
    async def encode_endpoint(request: EncodeRequest) -> EncodeResponse:
        return await encode_state(request)

    @application.get("/state")
    async def state_endpoint() -> dict:
        return await get_state()

    @application.get("/health", response_model=HealthResponse)
    async def health_endpoint() -> HealthResponse:
        return await health_check()

    @application.get("/vpa")
    async def vpa_endpoint() -> dict:
        return await get_vpa_recommendations()

    return application


app = create_app()


def run_server() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    run_server()
