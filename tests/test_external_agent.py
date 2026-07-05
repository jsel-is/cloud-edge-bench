"""Tests for the external Dueling DDQN agent server."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from external_agents.dqn.model import DuelingDDQNAgent
from external_agents.dqn.reward import reward_from_observation
from external_agents.dqn.server import create_app


def test_reward_from_observation() -> None:
    reward = reward_from_observation(
        {"metadata": {"sla": {"success_rate": 99.5, "p95_latency_ms": 120}}},
        action_idx=1,
    )
    assert -1.0 <= reward <= 1.0
    assert reward > 0.5


def test_dueling_ddqn_agent_act() -> None:
    agent = DuelingDDQNAgent(observation_dim=8, action_dim=3, device="cpu")
    state = np.random.rand(8).astype(np.float32)
    action = agent.act(state)
    assert action in {0, 1, 2}


def test_agent_health_endpoint() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["controller"] == "dueling-ddqn"


def test_agent_act_endpoint() -> None:
    client = TestClient(create_app())
    payload = {
        "experiment_id": "exp_test",
        "timestamp": "2026-01-01T12:00:00Z",
        "observation_type": "embedding",
        "observation": {
            "embedding": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "metadata": {
                "sla": {"success_rate": 98.0, "p95_latency_ms": 200},
                "services": [
                    {"name": "frontend", "cpu_pct": 80.0, "memory_pct": 10.0, "load_score": 90.0},
                    {"name": "cartservice", "cpu_pct": 10.0, "memory_pct": 5.0, "load_score": 15.0},
                ],
                "cluster_scope": True,
            },
        },
        "action_space": {
            "type": "scaling",
            "target_services": ["frontend", "cartservice"],
            "min_replicas": 1,
            "max_replicas": 5,
            "allowed_actions": ["scale_up", "scale_down", "maintain"],
        },
    }
    response = client.post("/act", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["action"] in {"scale_up", "scale_down", "maintain"}
    assert data["target_service"] == "frontend"
    assert "confidence" in data


def test_agent_online_learning_step() -> None:
    client = TestClient(create_app())
    payload = {
        "experiment_id": "exp_test",
        "timestamp": "2026-01-01T12:00:00Z",
        "observation_type": "embedding",
        "observation": {
            "embedding": [0.2] * 256,
            "metadata": {"sla": {"success_rate": 97.0, "p95_latency_ms": 250}},
        },
        "action_space": {"target_services": ["frontend"]},
    }
    client.post("/act", json=payload)
    response = client.post("/act", json=payload)
    assert response.status_code == 200
    health = client.get("/health").json()
    assert health["steps"] >= 2
