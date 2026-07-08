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
from pydantic import BaseModel, Field
from starlette.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from api.gui.controller_routes import get_controller_manager, register_controller_routes
from api.gui.dashboard import DashboardService
from api.gui.datasets import DatasetService
from api.gui.graph_format import graph_to_vis_format
from common.logging import configure_logging, get_logger
from experiments.runner import EXPERIMENT_ALIASES, ExperimentRunner
from graph_builder.topology import GraphBuilder
from storage.experiment_runtime import set_experiment_runtime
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


class AdvisorAnalyzeRequest(BaseModel):
    message: str = ""


class AdvisorModelRequest(BaseModel):
    model: str


def _resolve_experiment_id(experiment_id: str) -> str:
    return EXPERIMENT_ALIASES.get(experiment_id, experiment_id)


def _job_progress(job: dict[str, Any]) -> float:
    status = job.get("status")
    if status in {"running", "stopping"}:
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
    active = [
        (job_id, job)
        for job_id, job in _jobs.items()
        if job.get("status") in {"running", "stopping"}
    ]
    if active:
        job_id, job = max(active, key=lambda item: item[1].get("started_at", 0))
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
    _datasets = DatasetService()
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

        if any(job.get("status") in {"running", "stopping"} for job in _jobs.values()):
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
        set_experiment_runtime(resolved, "running")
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
                set_experiment_runtime(resolved, "failed")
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
        job["status"] = "stopping"
        experiment_id = job.get("experiment_id")
        if experiment_id:
            set_experiment_runtime(experiment_id, "stopping")
            _dashboard.set_experiment(experiment_id, "stopped")
        _runner.request_stop()
        logger.info("experiment_stop_requested", job_id=job_id, experiment_id=experiment_id)
        return JSONResponse(
            {
                "job_id": job_id,
                "status": "stopping",
                "experiment_id": experiment_id,
            }
        )

    @application.get("/api/jobs")
    async def list_jobs() -> JSONResponse:
        return JSONResponse(
            {"jobs": [_format_job(job_id, job) for job_id, job in _jobs.items()]}
        )

    @application.get("/api/datasets/catalog")
    async def datasets_catalog() -> JSONResponse:
        return JSONResponse(_datasets.catalog())

    @application.get("/api/datasets/load")
    async def datasets_load(
        group: str,
        file: str,
        item: str | None = None,
        limit: int = 2000,
    ) -> JSONResponse:
        try:
            payload = _datasets.load(group, file, item=item, limit=limit)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(payload)

    @application.post("/api/datasets/export-offline")
    async def datasets_export_offline(include_dry_run: bool = True) -> Response:
        from storage.offline_export import export_offline_transitions

        try:
            result = export_offline_transitions(
                base_dir=_datasets.base_dir,
                include_dry_run=include_dry_run,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if result["transitions"] == 0:
            raise HTTPException(
                status_code=409,
                detail="No transitions could be built. Need at least 2 controller action rows.",
            )

        file_path = _datasets.base_dir / result["latest_path"]
        return FileResponse(
            path=str(file_path),
            media_type="text/csv",
            filename="offline_transitions.csv",
            headers={"X-Export-Transitions": str(result["transitions"])},
        )

    @application.get("/api/datasets/export-offline/info")
    async def datasets_export_offline_info(include_dry_run: bool = True) -> JSONResponse:
        from storage.offline_export import prepare_offline_transitions

        result = prepare_offline_transitions(include_dry_run=include_dry_run)
        return JSONResponse(
            {
                "sources": result["sources"],
                "source_rows": result["source_rows"],
                "transitions": result["transition_count"],
                "state_dim": result["state_dim"],
                "output_path": "storage/logs/offline_training/transitions_latest.csv",
            }
        )

    @application.get("/api/advisor/config")
    async def advisor_config() -> JSONResponse:
        from api.gui.advisor import llm_settings

        cfg = llm_settings()
        return JSONResponse(cfg)

    @application.get("/api/advisor/chat")
    async def advisor_chat_history() -> JSONResponse:
        from storage.advisor_store import AdvisorStore

        return JSONResponse({"messages": AdvisorStore().load_chat()})

    @application.delete("/api/advisor/chat")
    async def advisor_chat_clear() -> JSONResponse:
        from storage.advisor_store import AdvisorStore

        AdvisorStore().clear_chat()
        return JSONResponse({"cleared": True})

    @application.put("/api/advisor/model")
    async def advisor_set_model(body: AdvisorModelRequest) -> JSONResponse:
        from api.gui.advisor import llm_settings, set_advisor_model

        model = body.model.strip()
        if not model:
            raise HTTPException(status_code=400, detail="model is required")
        saved = set_advisor_model(model)
        return JSONResponse({"model": saved, **llm_settings()})

    @application.get("/api/advisor/ollama/status")
    async def advisor_ollama_status() -> JSONResponse:
        from api.gui.advisor import ollama_runtime_status

        return JSONResponse(ollama_runtime_status())

    @application.post("/api/advisor/ollama/start")
    async def advisor_ollama_start() -> JSONResponse:
        from api.gui.advisor import start_ollama_serve

        return JSONResponse(start_ollama_serve())

    @application.post("/api/advisor/ollama/stop")
    async def advisor_ollama_stop() -> JSONResponse:
        from api.gui.advisor import stop_ollama_serve

        return JSONResponse(stop_ollama_serve())

    @application.get("/api/advisor/health")
    async def advisor_health() -> JSONResponse:
        from api.gui.advisor import check_llm_health, llm_settings, ollama_runtime_status

        health = await check_llm_health()
        payload: dict[str, Any] = {**llm_settings(), **health}
        if payload.get("provider") == "ollama":
            payload.update(ollama_runtime_status())
        return JSONResponse(payload)

    @application.post("/api/advisor/analyze")
    async def advisor_analyze(body: AdvisorAnalyzeRequest) -> JSONResponse:
        from api.gui.advisor import analyze_cluster, build_advisor_context
        from storage.advisor_store import AdvisorStore

        payload = await _build_payload()
        context = build_advisor_context(
            {
                "experiment": payload.get("experiment"),
                "latency": payload.get("latency"),
                "success_rate": payload.get("success_rate"),
                "node_load": payload.get("node_load"),
                "cluster_table": payload.get("cluster_table"),
            },
            payload.get("controllers"),
        )
        user_text = (body.message or "").strip() or "Analyze the cluster and suggest remediations."
        result = await analyze_cluster(context, user_text)

        store = AdvisorStore()
        reply = str(result.get("summary", ""))
        if result.get("fallback"):
            reply = f"{reply}\n\n(Using rule-based fallback — LLM was unavailable.)"
        messages = store.append_messages(
            [
                {"role": "user", "content": user_text, "timestamp": time.time()},
                {
                    "role": "assistant",
                    "content": reply,
                    "analysis": result,
                    "timestamp": time.time(),
                },
            ]
        )
        return JSONResponse({"context": context, "analysis": result, "messages": messages})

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
