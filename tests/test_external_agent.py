"""Tests for the external Dueling DDQN agent server."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from external_agents.dqn.model import DuelingDDQNAgent
from external_agents.dqn.reward import reward_from_observation
from external_agents.dqn.reward_function import compute_reward
from external_agents.dqn.server import create_app

_SAMPLE_OBSERVATION = {
    "metadata": {
        "sla": {"success_rate": 99.5, "p95_latency_ms": 120},
        "services": [
            {"name": "frontend", "cpu_pct": 40.0, "memory_pct": 30.0, "load_score": 70.0},
        ],
        "nodes": [
            {"cpu_capacity": 100.0, "cpu_used": 40.0, "mem_capacity": 100.0, "mem_used": 30.0},
            {"cpu_capacity": 100.0, "cpu_used": 80.0, "mem_capacity": 100.0, "mem_used": 70.0},
        ],
    }
}


def test_compute_reward_maintain_action() -> None:
    node_metrics = [
        {"cpu_capacity": 100.0, "cpu_used": 50.0, "mem_capacity": 100.0, "mem_used": 40.0},
    ]
    reward = compute_reward(0.5, 512.0, [0.4], 0, node_metrics)
    assert reward == 0.0


def test_compute_reward_scale_penalizes_load() -> None:
    node_metrics = [
        {"cpu_capacity": 100.0, "cpu_used": 90.0, "mem_capacity": 100.0, "mem_used": 80.0},
    ]
    maintain = compute_reward(0.9, 921.6, [0.8], 0, node_metrics)
    scale = compute_reward(0.9, 921.6, [0.8], 1, node_metrics)
    assert maintain == 0.0
    assert scale < maintain


def test_reward_from_observation_maintain() -> None:
    reward = reward_from_observation(_SAMPLE_OBSERVATION, action_idx=1)
    assert reward > 0.0  # 120 ms p95 is under 200 ms SLA


def test_reward_from_observation_penalizes_high_latency() -> None:
    high_latency = {
        "metadata": {
            "sla": {"success_rate": 99.0, "p95_latency_ms": 320},
            "nodes": [
                {"cpu_capacity": 100.0, "cpu_used": 40.0, "mem_capacity": 100.0, "mem_used": 30.0},
            ],
        }
    }
    good = reward_from_observation(_SAMPLE_OBSERVATION, action_idx=1)
    bad = reward_from_observation(high_latency, action_idx=1)
    assert bad < good
    assert bad < 0.0


def test_reward_from_observation_scale_up() -> None:
    maintain = reward_from_observation(_SAMPLE_OBSERVATION, action_idx=1)
    scale_up = reward_from_observation(_SAMPLE_OBSERVATION, action_idx=2)
    assert maintain > 0.0
    assert scale_up != maintain


def test_dueling_ddqn_agent_act() -> None:
    agent = DuelingDDQNAgent(observation_dim=8, action_dim=3, device="cpu")
    state = np.random.rand(8).astype(np.float32)
    action = agent.act(state)
    assert action in {0, 1, 2}


def test_dueling_ddqn_agent_reset() -> None:
    agent = DuelingDDQNAgent(observation_dim=8, action_dim=3, device="cpu")
    agent.steps = 100
    agent.epsilon = 0.2
    agent.remember(np.zeros(8), 1, 0.5, np.zeros(8), False)
    agent.reset()
    assert agent.steps == 0
    assert agent.epsilon == 1.0
    assert len(agent.memory) == 0


def test_agent_reset_endpoint() -> None:
    client = TestClient(create_app())
    payload = {
        "experiment_id": "exp_test",
        "timestamp": "2026-01-01T12:00:00Z",
        "observation_type": "embedding",
        "observation": {
            "embedding": [0.1] * 256,
            "metadata": {"sla": {"success_rate": 99.0, "p95_latency_ms": 100}},
        },
        "action_space": {"target_services": ["frontend"]},
    }
    client.post("/act", json=payload)
    response = client.post("/checkpoint/reset")
    assert response.status_code == 200
    data = response.json()
    assert data["reset"] is True
    assert data["epsilon"] == 1.0
    assert data["steps"] == 0
    assert data["memory"] == 0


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
                "nodes": [
                    {"cpu_capacity": 100.0, "cpu_used": 80.0, "mem_capacity": 100.0, "mem_used": 10.0},
                    {"cpu_capacity": 100.0, "cpu_used": 10.0, "mem_capacity": 100.0, "mem_used": 5.0},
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
            "metadata": {
                "sla": {"success_rate": 97.0, "p95_latency_ms": 250},
                "nodes": [
                    {"cpu_capacity": 100.0, "cpu_used": 55.0, "mem_capacity": 100.0, "mem_used": 45.0},
                ],
            },
        },
        "action_space": {"target_services": ["frontend"]},
    }
    client.post("/act", json=payload)
    response = client.post("/act", json=payload)
    assert response.status_code == 200
    health = client.get("/health").json()
    assert health["steps"] >= 2
