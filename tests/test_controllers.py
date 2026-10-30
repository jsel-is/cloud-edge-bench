"""Tests for controller abstraction and API."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.gui.app import create_gui_app
from api.gui.controller_routes import set_controller_manager
from controllers.adapters.external_http import ExternalHTTPControllerAdapter
from controllers.adapters.threshold import ThresholdControllerAdapter
from controllers.manager import ControllerManager
from controllers.safety import SafetyValidator, resolve_replicas
from controllers.types import ControllerAction, Observation
from storage.controller_io import ControllerStorage


@pytest.fixture
def manager(tmp_path) -> ControllerManager:
    storage = ControllerStorage(base_dir=tmp_path)
    return ControllerManager(storage=storage, executor=MagicMock())


def test_resolve_replicas_actions() -> None:
    assert resolve_replicas(ControllerAction("maintain", "frontend"), 3, 1, 10) == 3
    assert resolve_replicas(ControllerAction("scale_up", "frontend"), 3, 1, 10) == 4
    assert resolve_replicas(ControllerAction("scale_down", "frontend"), 3, 1, 10) == 2
    assert resolve_replicas(ControllerAction("set_replicas", "frontend", replicas=7), 3, 1, 10) == 7


def test_controller_action_from_response_reads_nested_target() -> None:
    action = ControllerAction.from_response(
        {
            "action": "scale_down",
            "confidence": 0.8,
            "metadata": {"target_service": "frontend", "desired_replicas": 4},
        }
    )
    assert action.target_service == "frontend"
    assert action.replicas == 4
    assert action.action == "scale_down"


def test_controller_action_from_response_prefers_top_level_target() -> None:
    action = ControllerAction.from_response(
        {
            "action": "scale_up",
            "target_service": "cartservice",
            "replicas": 3,
            "metadata": {"target_service": "frontend"},
        }
    )
    assert action.target_service == "cartservice"
    assert action.replicas == 3


def test_safety_rejects_unknown_service() -> None:
    validator = SafetyValidator()
    action = ControllerAction("scale_up", "unknown-svc")
    result = validator.validate(
        action,
        {"target_namespace": "ns", "min_replicas": 1, "max_replicas": 10, "target_services": []},
        {"namespace": "ns", "services": [{"service": "frontend", "running_pods": 1}]},
        current_replicas=2,
        resolved_replicas=3,
        requesting_controller_id="ppo",
        mode="active",
    )
    assert not result.valid
    assert "unknown-svc" in result.reason


def test_threshold_controller_act() -> None:
    adapter = ThresholdControllerAdapter({"latency_threshold_ms": 200, "success_rate_threshold": 99})
    adapter.connect()
    obs = Observation(
        experiment_id="exp",
        timestamp="2026-01-01T12:00:00Z",
        observation_type="raw",
        observation={"metadata": {"sla": {"p95_latency_ms": 400, "success_rate": 98}}},
        action_space={"target_services": ["frontend"], "min_replicas": 1, "max_replicas": 10},
    )
    action = adapter.act(obs)
    assert action.action == "scale_up"
    assert action.target_service == "frontend"


def test_hpa_scales_up_on_high_cpu() -> None:
    from controllers.adapters.hpa import HPAControllerAdapter, hpa_desired_replicas

    assert hpa_desired_replicas(1, 90.0, target_cpu=70.0, min_replicas=1, max_replicas=10) >= 2
    adapter = HPAControllerAdapter({"target_cpu_util_pct": 70, "min_replicas": 1, "max_replicas": 10})
    obs = Observation(
        experiment_id="exp",
        timestamp="2026-01-01T12:00:00Z",
        observation_type="raw",
        observation={
            "metadata": {
                "services": [
                    {
                        "name": "frontend",
                        "cpu_pct": 95.0,
                        "memory_pct": 40.0,
                        "load_score": 135.0,
                        "running_pods": 1,
                        "pod_count": 1,
                    }
                ]
            }
        },
        action_space={
            "target_services": ["frontend"],
            "min_replicas": 1,
            "max_replicas": 10,
            "target_cpu_util_pct": 70,
        },
    )
    action = adapter.act(obs)
    assert action.target_service == "frontend"
    assert action.action == "set_replicas"
    assert action.replicas is not None and action.replicas > 1
    assert action.metadata.get("hpa_verb") == "scale_up"


@patch("httpx.Client")
def test_external_http_act(mock_client_cls) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value.__enter__.return_value = mock_client
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "action": "set_replicas",
        "target_service": "frontend",
        "replicas": 4,
        "confidence": 0.9,
    }
    mock_client.post.return_value = mock_resp

    adapter = ExternalHTTPControllerAdapter(
        {"controller_name": "PPO", "endpoint_url": "http://localhost:9000/act", "timeout_ms": 500}
    )
    obs = Observation(
        experiment_id="exp",
        timestamp="2026-01-01T12:00:00Z",
        observation_type="embedding",
        observation={"embedding": [0.1]},
        action_space={"target_services": ["frontend"], "min_replicas": 1, "max_replicas": 10},
    )
    action = adapter.act(obs)
    assert action.action == "set_replicas"
    assert action.replicas == 4


def test_controller_catalog_endpoint(manager, tmp_path) -> None:
    set_controller_manager(manager)
    app = create_gui_app()
    client = TestClient(app)
    response = client.get("/api/controllers/catalog")
    assert response.status_code == 200
    data = response.json()
    assert len(data["controllers"]) >= 5
    names = {c["name"] for c in data["controllers"]}
    assert "Kubernetes HPA" in names
    assert "External PPO Controller" in names


def test_select_and_config(manager) -> None:
    set_controller_manager(manager)
    app = create_gui_app()
    client = TestClient(app)

    response = client.post("/api/controllers/select", json={"controller_id": "ppo"})
    assert response.status_code == 200

    response = client.put(
        "/api/controllers/config/ppo",
        json={"endpoint_url": "http://localhost:9100/act", "min_replicas": 2},
    )
    assert response.status_code == 200
    assert response.json()["config"]["endpoint_url"] == "http://localhost:9100/act"
    assert response.json()["config"]["min_replicas"] == 2


def test_validate_controller(manager) -> None:
    set_controller_manager(manager)
    app = create_gui_app()
    client = TestClient(app)
    client.post("/api/controllers/select", json={"controller_id": "ppo"})
    response = client.post("/api/controllers/validate")
    assert response.status_code == 200
    assert response.json()["valid"] is True


def test_controller_snapshot_in_dashboard(manager) -> None:
    set_controller_manager(manager)
    app = create_gui_app()
    client = TestClient(app)
    response = client.get("/api/dashboard/snapshot")
    assert response.status_code == 200
    assert "controllers" in response.json()
