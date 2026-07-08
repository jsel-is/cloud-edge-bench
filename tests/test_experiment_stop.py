"""Tests for experiment stop handling."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from experiments.runner import ExperimentRunner


@pytest.mark.asyncio
async def test_stop_during_warmup_exits_quickly() -> None:
    runner = ExperimentRunner()
    scenario = runner.experiments.experiments["normal"]
    scenario.warmup_seconds = 60
    scenario.duration_seconds = 600

    with (
        patch.object(runner.storage, "begin_experiment_metrics"),
        patch.object(runner.storage, "append_experiment_metrics"),
        patch.object(runner.storage, "save_experiment_summary"),
        patch.object(runner.workload, "run_profile", new_callable=AsyncMock, return_value={"stopped": True}),
        patch.object(runner.collector, "collect_all", new_callable=AsyncMock),
        patch.object(runner.workload_inspector, "get_workload_snapshot", new_callable=AsyncMock, return_value={}),
        patch.object(runner.graph_builder, "build_from_telemetry") as build,
    ):
        graph = MagicMock()
        graph.snapshot.to_dict.return_value = {"nodes": [], "edges": [], "metadata": {}}
        build.return_value = graph

        task = asyncio.create_task(runner.run("normal"))
        await asyncio.sleep(0.2)
        runner.request_stop()
        result = await asyncio.wait_for(task, timeout=5)

    assert result["stopped"] is True


def test_stop_endpoint_marks_job_stopping() -> None:
    from api.gui.app import create_gui_app

    app = create_gui_app()
    from fastapi.testclient import TestClient

    client = TestClient(app)
    with patch("api.gui.app._runner") as mock_runner:
        mock_runner.list_experiments.return_value = {"normal": MagicMock(name="Normal", duration_seconds=60)}
        mock_runner.run = MagicMock()

        from api.gui import app as app_module

        job_id = "abc12345"
        app_module._jobs[job_id] = {
            "experiment_id": "normal",
            "name": "Normal",
            "status": "running",
            "started_at": 0,
            "duration_seconds": 60,
        }

        response = client.post("/api/stop")
        assert response.status_code == 200
        assert response.json()["status"] == "stopping"
        assert app_module._jobs[job_id]["status"] == "stopping"
        mock_runner.request_stop.assert_called_once()

        app_module._jobs.clear()
