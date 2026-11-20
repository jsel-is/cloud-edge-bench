"""Controller API routes for the research dashboard."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from controllers.catalog import get_controller
from controllers.manager import ControllerManager

_router = APIRouter(prefix="/api/controllers", tags=["controllers"])
_manager: ControllerManager | None = None


def get_controller_manager() -> ControllerManager:
    global _manager
    if _manager is None:
        _manager = ControllerManager()
    return _manager


def set_controller_manager(manager: ControllerManager) -> None:
    global _manager
    _manager = manager


class ConfigUpdate(BaseModel):
    controller_name: str | None = None
    endpoint_url: str | None = None
    observation_type: str | None = None
    action_type: str | None = None
    decision_interval_seconds: int | None = None
    target_namespace: str | None = None
    target_workloads: list[str] | None = None
    target_services: list[str] | None = None
    min_replicas: int | None = None
    max_replicas: int | None = None
    scaling_policy: str | None = None
    target_cpu_util_pct: float | None = None
    timeout_ms: int | None = None
    fallback_policy: str | None = None
    cooldown_seconds: int | None = None
    mop_enabled: bool | None = None
    mop_sla_threshold_ms: float | None = Field(default=None, gt=0)
    mop_collect_outcomes: bool | None = None
    mop_endpoint_service: str | None = None
    mop_traffic_service: str | None = None
    mop_prometheus_service: str | None = None
    mop_prometheus_url: str | None = None
    mop_measurement_window_seconds: int | None = Field(default=None, ge=1)
    mop_collection_interval_seconds: float | None = Field(default=None, gt=0)


class SelectRequest(BaseModel):
    controller_id: str


def register_controller_routes(router: APIRouter | None = None) -> APIRouter:
    """Attach controller endpoints; returns the router for inclusion."""
    target = router or _router
    manager = get_controller_manager()

    @target.get("")
    async def list_controllers() -> JSONResponse:
        return JSONResponse(manager.snapshot())

    @target.get("/catalog")
    async def catalog() -> JSONResponse:
        return JSONResponse({"controllers": manager.list_controllers()})

    @target.get("/workloads")
    async def workload_catalog() -> JSONResponse:
        from controllers.workloads import list_workload_catalog

        return JSONResponse({"workloads": list_workload_catalog()})

    @target.post("/select")
    async def select_controller(body: SelectRequest) -> JSONResponse:
        try:
            manager.select(body.controller_id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"selected_id": body.controller_id})

    @target.get("/config")
    async def get_config(controller_id: str | None = None) -> JSONResponse:
        return JSONResponse({"config": manager.get_config(controller_id)})

    @target.put("/config/{controller_id}")
    async def update_config(controller_id: str, body: ConfigUpdate) -> JSONResponse:
        try:
            updated = manager.set_config(controller_id, body.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse({"config": updated})

    @target.post("/connect")
    async def connect(controller_id: str | None = None) -> JSONResponse:
        result = manager.connect(controller_id)
        return JSONResponse(result)

    @target.post("/validate")
    async def validate(controller_id: str | None = None) -> JSONResponse:
        return JSONResponse(manager.validate(controller_id))

    @target.post("/start")
    async def start() -> JSONResponse:
        result = await manager.start(dry_run=False)
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("message", "Start failed"))
        return JSONResponse(result)

    @target.post("/stop")
    async def stop() -> JSONResponse:
        return JSONResponse(await manager.stop())

    @target.post("/dry-run")
    async def dry_run() -> JSONResponse:
        result = await manager.start(dry_run=True)
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result.get("message", "Dry run failed"))
        return JSONResponse(result)

    @target.post("/save-checkpoint")
    async def save_agent_checkpoint() -> JSONResponse:
        definition = get_controller(manager.selected_id)
        if definition is None or definition.adapter != "external_http":
            raise HTTPException(status_code=400, detail="Selected controller is not an external agent")
        config = manager.configs.get(manager.selected_id, {})
        base = str(config.get("endpoint_url", "")).rsplit("/", 1)[0]
        import httpx

        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.post(f"{base}/checkpoint/save")
                resp.raise_for_status()
                return JSONResponse(resp.json())
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Agent checkpoint save failed: {exc}") from exc

    @target.post("/reset-agent")
    async def reset_agent_checkpoint() -> JSONResponse:
        definition = get_controller(manager.selected_id)
        if definition is None or definition.adapter != "external_http":
            raise HTTPException(status_code=400, detail="Selected controller is not an external agent")
        config = manager.configs.get(manager.selected_id, {})
        base = str(config.get("endpoint_url", "")).rsplit("/", 1)[0]
        import httpx

        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(f"{base}/checkpoint/reset")
                resp.raise_for_status()
                return JSONResponse(resp.json())
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Agent reset failed: {exc}") from exc

    @target.post("/reset")
    async def reset() -> JSONResponse:
        return JSONResponse(manager.reset())

    return target
