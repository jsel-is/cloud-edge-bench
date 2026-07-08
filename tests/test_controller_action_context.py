"""Tests for controller action context fields in CSV history."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from controllers.manager import ControllerManager
from storage.controller_io import ACTION_HISTORY_FIELDS, ControllerStorage
from storage.experiment_runtime import set_experiment_runtime
from storage.metrics import summarize_cluster_utilization


@pytest.fixture
def manager(tmp_path) -> ControllerManager:
    storage = ControllerStorage(base_dir=tmp_path)
    mgr = ControllerManager(storage=storage, executor=MagicMock())
    mgr.selected_id = "threshold"
    mgr.configs["threshold"] = {
        "target_namespace": "cloud-edge-bench",
        "min_replicas": 1,
        "max_replicas": 10,
        "target_services": ["frontend"],
        "observation_type": "raw",
    }
    return mgr


def test_summarize_cluster_utilization() -> None:
    rows = [
        {
            "node_name": "edge-1",
            "tier": "edge",
            "cpu_utilization_pct": 20.0,
            "memory_utilization_pct": 40.0,
            "network_utilization_pct": 5.0,
            "pod_count": 3,
        },
        {
            "node_name": "cloud-1",
            "tier": "cloud",
            "cpu_utilization_pct": 60.0,
            "memory_utilization_pct": 30.0,
            "network_utilization_pct": 10.0,
            "pod_count": 8,
        },
    ]
    summary = summarize_cluster_utilization(rows)
    assert summary["cluster_cpu_avg_pct"] == 40.0
    assert summary["cluster_memory_avg_pct"] == 35.0
    assert summary["cluster_peak_util_pct"] == 60.0
    assert summary["node_count"] == 2
    nodes = json.loads(summary["node_utilization_json"])
    assert len(nodes) == 2
    assert nodes[0]["utilization"] == 40.0


def test_action_context_includes_experiment_and_utilization(manager, tmp_path) -> None:
    set_experiment_runtime("bursty_iot", "running", base_dir=tmp_path)
    workloads = {
        "namespace": "cloud-edge-bench",
        "cluster_nodes": [
            {"name": "k3d-agent-0", "tier": "edge"},
            {"name": "k3d-server-0", "tier": "cloud"},
        ],
        "pods": [
            {
                "service": "frontend",
                "node": "k3d-agent-0",
                "node_tier": "edge",
                "cpu_utilization_pct": 55.0,
                "memory_utilization_pct": 45.0,
            }
        ],
        "services": [{"service": "frontend", "running_pods": 1}],
    }
    telemetry = {"application_metrics": {}, "network_metrics": {}, "node_metrics": {}}
    context = manager._action_context(1.0, workloads, telemetry)

    assert context["experiment_running"] is True
    assert context["experiment_id"] == "bursty_iot"
    assert context["experiment_status"] == "running"
    assert context["node_count"] >= 1
    assert context["cluster_peak_util_pct"] >= 0.0
    nodes = json.loads(context["node_utilization_json"])
    assert isinstance(nodes, list)


def test_action_csv_migrates_headers(tmp_path) -> None:
    legacy_path = tmp_path / "logs" / "controllers" / "action_history.csv"
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text(
        "timestamp,controller,service,observation_type,action,old_replicas,new_replicas,"
        "accepted,rejection_reason,latency_ms,success_rate,sla_status,mode,reward_preview\n"
        "1.0,threshold,frontend,raw,maintain,1,1,True,,10,100,healthy,active,0.9\n",
        encoding="utf-8",
    )

    storage = ControllerStorage(base_dir=tmp_path)
    storage.append_action(
        {
            "timestamp": 2.0,
            "controller": "threshold",
            "service": "frontend",
            "observation_type": "raw",
            "action": "maintain",
            "old_replicas": 1,
            "new_replicas": 1,
            "accepted": True,
            "rejection_reason": "",
            "latency_ms": 12,
            "success_rate": 100,
            "sla_status": "healthy",
            "mode": "active",
            "reward_preview": 0.95,
            "experiment_running": False,
            "experiment_id": "",
            "experiment_status": "idle",
            "cluster_cpu_avg_pct": 10.0,
            "cluster_memory_avg_pct": 20.0,
            "cluster_network_avg_pct": 5.0,
            "cluster_peak_util_pct": 20.0,
            "node_count": 1,
            "node_utilization_json": "[]",
        }
    )

    with legacy_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ACTION_HISTORY_FIELDS
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0]["experiment_running"] == ""
    assert rows[1]["experiment_running"] == "False"
