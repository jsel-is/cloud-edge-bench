"""Tests for offline RL transition export."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.gui.app import create_gui_app
from storage.offline_export import (
    OFFLINE_STATE_DIM,
    export_offline_transitions,
    prepare_offline_transitions,
    row_to_state,
)


def _write_action_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "timestamp",
        "controller",
        "service",
        "action",
        "old_replicas",
        "new_replicas",
        "accepted",
        "success_rate",
        "sla_status",
        "mode",
        "reward_preview",
        "experiment_running",
        "experiment_id",
        "experiment_status",
        "cluster_cpu_avg_pct",
        "cluster_memory_avg_pct",
        "cluster_network_avg_pct",
        "cluster_peak_util_pct",
        "node_count",
        "node_utilization_json",
        "latency_ms",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


@pytest.fixture
def action_root(tmp_path: Path) -> Path:
    rows = [
        {
            "timestamp": "100.0",
            "controller": "dueling_ddqn",
            "service": "frontend",
            "action": "maintain",
            "old_replicas": "2",
            "new_replicas": "2",
            "accepted": "True",
            "success_rate": "99.0",
            "sla_status": "healthy",
            "mode": "active",
            "reward_preview": "0.12",
            "experiment_running": "True",
            "experiment_id": "disaster",
            "experiment_status": "running",
            "cluster_cpu_avg_pct": "40.0",
            "cluster_memory_avg_pct": "35.0",
            "cluster_peak_util_pct": "45.0",
            "node_count": "2",
            "node_utilization_json": '[{"cpu_pct":40,"memory_pct":35}]',
        },
        {
            "timestamp": "110.0",
            "controller": "dueling_ddqn",
            "service": "frontend",
            "action": "scale_up",
            "old_replicas": "2",
            "new_replicas": "3",
            "accepted": "True",
            "success_rate": "98.0",
            "sla_status": "warning",
            "mode": "active",
            "reward_preview": "-0.05",
            "experiment_running": "True",
            "experiment_id": "disaster",
            "experiment_status": "running",
            "cluster_cpu_avg_pct": "70.0",
            "cluster_memory_avg_pct": "65.0",
            "cluster_peak_util_pct": "75.0",
            "node_count": "2",
            "node_utilization_json": '[{"cpu_pct":70,"memory_pct":65}]',
        },
        {
            "timestamp": "120.0",
            "controller": "dueling_ddqn",
            "service": "frontend",
            "action": "maintain",
            "old_replicas": "3",
            "new_replicas": "3",
            "accepted": "True",
            "success_rate": "99.5",
            "sla_status": "healthy",
            "mode": "active",
            "reward_preview": "0.15",
            "experiment_running": "False",
            "experiment_id": "disaster",
            "experiment_status": "completed",
            "cluster_cpu_avg_pct": "30.0",
            "cluster_memory_avg_pct": "25.0",
            "cluster_peak_util_pct": "35.0",
            "node_count": "2",
            "node_utilization_json": '[{"cpu_pct":30,"memory_pct":25}]',
        },
    ]
    _write_action_csv(tmp_path / "logs" / "controllers" / "action_history.csv", rows)
    return tmp_path


def test_row_to_state_has_fixed_dimension() -> None:
    state = row_to_state({"cluster_cpu_avg_pct": "50", "success_rate": "100"})
    assert len(state) == OFFLINE_STATE_DIM


def test_build_transitions_from_action_rows(action_root: Path) -> None:
    prepared = prepare_offline_transitions(action_root, include_dry_run=False)
    assert prepared["transition_count"] == 2
    first = prepared["transitions"][0]
    assert first["action_idx"] == 1
    assert first["state_0"] == pytest.approx(0.4)
    assert "next_state_0" in first


def test_export_offline_transitions_writes_files(action_root: Path) -> None:
    result = export_offline_transitions(action_root, include_dry_run=False)
    assert result["transitions"] == 2
    latest = action_root / result["latest_path"]
    assert latest.exists()
    with latest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["action"] == "maintain"


def test_export_offline_api(action_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "api.gui.datasets.get_settings",
        lambda: type("S", (), {"data_dir": action_root})(),
    )
    client = TestClient(create_gui_app())
    response = client.post("/api/datasets/export-offline?include_dry_run=false")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert response.headers.get("X-Export-Transitions") == "2"
