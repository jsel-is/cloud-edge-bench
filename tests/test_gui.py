"""Tests for dashboard snapshot and WebSocket."""

import pytest
from api.gui.app import create_gui_app
from api.gui.dashboard import DashboardService
from storage.metrics import sla_status
from fastapi.testclient import TestClient


def test_sla_status_thresholds() -> None:
    assert sla_status(99.5) == "healthy"
    assert sla_status(97.0) == "warning"
    assert sla_status(90.0) == "critical"


def test_build_topology_format() -> None:
    from storage.metrics import build_node_utilization

    graph_dict = {
        "timestamp": 1.0,
        "nodes": [
            {"id": "node:cloud-1", "node_type": "cloud", "name": "cloud-1", "features": [0.5, 0.4]},
            {"id": "service:frontend", "node_type": "service", "name": "frontend", "features": [0.2, 0.3]},
        ],
        "edges": [
            {"source": "node:cloud-1", "target": "service:frontend", "edge_type": "placement", "features": [0.05]},
        ],
        "metadata": {"app_metrics": {}, "cluster": "cloud-edge-bench"},
    }
    workloads = {
        "services": [{"service": "frontend", "running_pods": 1, "pod_count": 1}],
        "pods": [],
        "cluster_nodes": [
            {"name": "k3d-cloud-edge-bench-server-0", "tier": "cloud"},
            {"name": "k3d-cloud-edge-bench-agent-0", "tier": "edge"},
        ],
    }
    rows = build_node_utilization(1.0, workloads, graph_dict, {})
    assert len(rows) == 2
    server = next(r for r in rows if "server" in r["node_name"])
    assert server["cpu_utilization_pct"] == 50.0
    assert server["tier"] == "cloud"


@pytest.mark.asyncio
async def test_dashboard_snapshot() -> None:
    service = DashboardService()
    snapshot = await service.build_snapshot(jobs={})
    assert "topology" in snapshot
    assert "node_load" in snapshot
    assert "latency" in snapshot
    assert "success_rate" in snapshot
    assert "cluster_table" in snapshot
    assert snapshot["experiment"]["status"] in {"idle", "running", "completed", "failed", "stopped"}


def test_dashboard_snapshot_endpoint() -> None:
    app = create_gui_app()
    client = TestClient(app)
    response = client.get("/api/dashboard/snapshot")
    assert response.status_code == 200
    data = response.json()
    assert "topology" in data
    assert "latency" in data
    assert "experiments" in data


def test_list_experiments_endpoint() -> None:
    app = create_gui_app()
    client = TestClient(app)
    response = client.get("/api/experiments")
    assert response.status_code == 200
    data = response.json()
    assert "experiments" in data
    assert len(data["experiments"]) >= 1
    assert "id" in data["experiments"][0]


def test_run_unknown_experiment() -> None:
    app = create_gui_app()
    client = TestClient(app)
    response = client.post("/api/run/not-a-real-experiment")
    assert response.status_code == 404


def test_stop_without_running_experiment() -> None:
    app = create_gui_app()
    client = TestClient(app)
    response = client.post("/api/stop")
    assert response.status_code == 409


def test_gui_topology_endpoint() -> None:
    app = create_gui_app()
    client = TestClient(app)
    response = client.get("/api/graph/topology")
    assert response.status_code == 200
    data = response.json()
    assert "nodes" in data
    assert "edges" in data
