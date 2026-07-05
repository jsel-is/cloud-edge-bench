"""Research monitoring dashboard server."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from api.gui.controller_routes import get_controller_manager, register_controller_routes
from api.gui.dashboard import DashboardService
from api.gui.graph_format import graph_to_vis_format
from common.logging import configure_logging, get_logger
from experiments.runner import EXPERIMENT_ALIASES, ExperimentRunner
from graph_builder.topology import GraphBuilder
from telemetry.collectors.collector import TelemetryCollector
from telemetry.collectors.workload_view import ClusterWorkloadInspector
from experiments.focus import describe_experiment_focus
from telemetry.schemas.config import get_settings, load_experiments, load_topology

logger = get_logger(__name__)

_gui_app: FastAPI | None = None
_dashboard: DashboardService | None = None
_runner: ExperimentRunner | None = None
_workload_inspector: ClusterWorkloadInspector | None = None
_jobs: dict[str, dict[str, Any]] = {}
_ws_clients: set[WebSocket] = set()
_frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def _resolve_experiment_id(experiment_id: str) -> str:
    return EXPERIMENT_ALIASES.get(experiment_id, experiment_id)


def _job_progress(job: dict[str, Any]) -> float:
    status = job.get("status")
    if status == "running":
        duration = job.get("duration_seconds") or 1
        elapsed = time.time() - job.get("started_at", time.time())
        return round(min(100.0, max(0.0, (elapsed / duration) * 100)), 1)
    if status in {"completed", "stopped"}:
        return 100.0
    return 0.0


def _format_job(job_id: str, job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "experiment_id": job.get("experiment_id"),
        "name": job.get("name"),
        "status": job.get("status"),
        "started_at": job.get("started_at"),
        "duration_seconds": job.get("duration_seconds"),
        "progress": _job_progress(job),
        "samples": job.get("result", {}).get("samples") if job.get("result") else None,
        "error": job.get("error"),
    }


def _active_job() -> dict[str, Any] | None:
    running = [
        (job_id, job) for job_id, job in _jobs.items() if job.get("status") == "running"
    ]
    if running:
        job_id, job = max(running, key=lambda item: item[1].get("started_at", 0))
        return _format_job(job_id, job)
    return None


def _experiments_catalog() -> list[dict[str, Any]]:
    experiments = load_experiments()
    topology = load_topology()
    return [
        {
            "id": exp_id,
            "name": scenario.name,
            "description": scenario.description,
            "duration_seconds": scenario.duration_seconds,
            "workload_profile": scenario.workload_profile,
            "network_profile": scenario.network_profile,
            "chaos_events": len(scenario.chaos),
            "warmup_seconds": scenario.warmup_seconds,
            **describe_experiment_focus(scenario, topology),
        }
        for exp_id, scenario in experiments.experiments.items()
    ]


def create_gui_app() -> FastAPI:
    """Create the research dashboard server."""
    global _gui_app, _dashboard, _runner, _workload_inspector
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(title="Cloud-edge Bench")
    _workload_inspector = ClusterWorkloadInspector(namespace="cloud-edge-bench")
    _dashboard = DashboardService(workload_inspector=_workload_inspector)
    _runner = ExperimentRunner()
    application.include_router(register_controller_routes())

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if _frontend_dist.exists():
        assets_dir = _frontend_dist / "assets"
        if assets_dir.exists():
            application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    async def _build_payload() -> dict[str, Any]:
        payload = await _dashboard.build_snapshot(jobs=_jobs)
        payload["experiments"] = _experiments_catalog()
        payload["active_job"] = _active_job()
        payload["recent_jobs"] = [
            _format_job(job_id, job)
            for job_id, job in sorted(
                _jobs.items(),
                key=lambda item: item[1].get("started_at", 0),
                reverse=True,
            )[:5]
        ]
        payload["controllers"] = get_controller_manager().snapshot()
        return payload

    @application.get("/api/dashboard/snapshot")
    async def dashboard_snapshot() -> JSONResponse:
        return JSONResponse(await _build_payload())

    @application.get("/api/experiments")
    async def list_experiments() -> JSONResponse:
        return JSONResponse({"experiments": _experiments_catalog()})

    @application.post("/api/run/{experiment_id}")
    async def run_experiment(experiment_id: str) -> JSONResponse:
        resolved = _resolve_experiment_id(experiment_id)
        if resolved not in _runner.list_experiments():
            raise HTTPException(status_code=404, detail=f"Unknown experiment: {experiment_id}")

        if any(job.get("status") == "running" for job in _jobs.values()):
            raise HTTPException(status_code=409, detail="An experiment is already running")

        scenario = _runner.list_experiments()[resolved]
        job_id = str(uuid.uuid4())[:8]
        _jobs[job_id] = {
            "experiment_id": resolved,
            "name": scenario.name,
            "status": "running",
            "started_at": time.time(),
            "duration_seconds": scenario.duration_seconds,
        }
        _dashboard.set_experiment(resolved, "running")

        def _run_in_thread() -> None:
            try:
                result = asyncio.run(_runner.run(resolved))
                if result.get("stopped"):
                    _jobs[job_id]["status"] = "stopped"
                    _dashboard.set_experiment(resolved, "stopped")
                else:
                    _jobs[job_id]["status"] = "completed"
                    _dashboard.set_experiment(resolved, "completed")
                _jobs[job_id]["result"] = {
                    "samples": result.get("samples_collected", 0),
                    "duration": result.get("duration_seconds", 0),
                    "traffic": result.get("workload_summary"),
                }
            except Exception as exc:
                _jobs[job_id]["status"] = "failed"
                _jobs[job_id]["error"] = str(exc)
                _dashboard.set_experiment(resolved, "failed")
                logger.error("experiment_failed", job_id=job_id, error=str(exc))

        thread = threading.Thread(target=_run_in_thread, daemon=True)
        thread.start()
        return JSONResponse({"job_id": job_id, "status": "started", "experiment_id": resolved})

    @application.post("/api/stop")
    async def stop_experiment() -> JSONResponse:
        running = [
            (job_id, job) for job_id, job in _jobs.items() if job.get("status") == "running"
        ]
        if not running:
            raise HTTPException(status_code=409, detail="No experiment is running")

        job_id, job = max(running, key=lambda item: item[1].get("started_at", 0))
        _runner.request_stop()
        logger.info("experiment_stop_requested", job_id=job_id, experiment_id=job.get("experiment_id"))
        return JSONResponse(
            {
                "job_id": job_id,
                "status": "stopping",
                "experiment_id": job.get("experiment_id"),
            }
        )

    @application.get("/api/jobs")
    async def list_jobs() -> JSONResponse:
        return JSONResponse(
            {"jobs": [_format_job(job_id, job) for job_id, job in _jobs.items()]}
        )

    @application.get("/api/graph/topology")
    async def graph_topology() -> JSONResponse:
        collector = TelemetryCollector()
        builder = GraphBuilder()
        telemetry = await collector.collect_all()
        graph = builder.build_from_telemetry(telemetry)
        return JSONResponse(graph_to_vis_format(graph.to_dict()))

    @application.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "clients": len(_ws_clients),
                "jobs_running": sum(1 for j in _jobs.values() if j["status"] == "running"),
            }
        )

    @application.websocket("/api/ws/dashboard")
    async def dashboard_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        _ws_clients.add(websocket)
        logger.info("dashboard_ws_connected", clients=len(_ws_clients))
        try:
            while True:
                await websocket.send_json(await _build_payload())
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.warning("dashboard_ws_error", error=str(exc))
        finally:
            _ws_clients.discard(websocket)
            logger.info("dashboard_ws_disconnected", clients=len(_ws_clients))

    @application.get("/{full_path:path}", response_model=None, include_in_schema=False)
    async def spa_fallback(full_path: str) -> Response:
        if full_path.startswith("api/"):
            return JSONResponse({"error": "Not found"}, status_code=404)
        index = _frontend_dist / "index.html"
        if index.exists():
            return FileResponse(index)
        return JSONResponse(
            {
                "message": "Dashboard UI not built. Run: cd frontend && npm install && npm run build",
                "api": "/api/dashboard/snapshot",
                "websocket": "/api/ws/dashboard",
            },
            status_code=503,
        )

    _gui_app = application
    return application


def main() -> None:
    """Run the dashboard server."""
    import uvicorn

    settings = get_settings()
    app = create_gui_app()
    uvicorn.run(app, host=settings.api_host, port=settings.gui_port)


if __name__ == "__main__":
    main()
