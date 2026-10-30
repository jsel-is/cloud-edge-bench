"""Built-in controller catalog."""

from __future__ import annotations

from controllers.types import ControllerDefinition

DEFAULT_RL_CONFIG = {
    "controller_name": "PPO",
    "endpoint_url": "http://localhost:9000/act",
    "observation_type": "embedding",
    "action_type": "scaling",
    "decision_interval_seconds": 10,
    "target_namespace": "cloud-edge-bench",
    "target_workloads": [],
    "target_services": [],
    "min_replicas": 1,
    "max_replicas": 10,
    "scaling_policy": "step",
    "target_cpu_util_pct": 70,
    "timeout_ms": 1000,
    "fallback_policy": "maintain",
    "cooldown_seconds": 30,
}

CONTROLLER_CATALOG: list[ControllerDefinition] = [
    ControllerDefinition(
        id="hpa",
        name="Kubernetes HPA",
        kind="kubernetes",
        adapter="hpa",
        observation_input="raw metrics",
        supported_actions=["scale_up", "scale_down", "maintain", "set_replicas"],
        default_config={
            "target_namespace": "cloud-edge-bench",
            "target_workloads": [],
            "target_services": [],
            "decision_interval_seconds": 15,
            "min_replicas": 1,
            "max_replicas": 10,
            "cooldown_seconds": 30,
            "target_cpu_util_pct": 70,
            "observation_type": "raw",
        },
    ),
    ControllerDefinition(
        id="ppo",
        name="External PPO Controller",
        kind="external",
        adapter="external_http",
        observation_input="embedding",
        supported_actions=["scale_up", "scale_down", "maintain", "set_replicas"],
        default_config={**DEFAULT_RL_CONFIG, "controller_name": "PPO", "endpoint_url": "http://localhost:9000/act"},
    ),
    ControllerDefinition(
        id="sac",
        name="External SAC Controller",
        kind="external",
        adapter="external_http",
        observation_input="embedding",
        supported_actions=["scale_up", "scale_down", "maintain", "set_replicas"],
        default_config={**DEFAULT_RL_CONFIG, "controller_name": "SAC", "endpoint_url": "http://localhost:9001/act"},
    ),
    ControllerDefinition(
        id="dueling_ddqn",
        name="External Dueling DDQN Controller",
        kind="external",
        adapter="external_http",
        observation_input="embedding",
        supported_actions=["scale_up", "scale_down", "maintain", "set_replicas"],
        default_config={
            **DEFAULT_RL_CONFIG,
            "controller_name": "Dueling DDQN",
            "endpoint_url": "http://localhost:9002/act",
            "scaling_policy": "utilization",
            "target_cpu_util_pct": 70,
        },
    ),
    ControllerDefinition(
        id="memoir",
        name="MEMOIR Dreamer Controller",
        kind="external",
        adapter="external_http",
        observation_input="raw metrics",
        supported_actions=["scale_up", "scale_down", "maintain", "set_replicas"],
        default_config={
            **DEFAULT_RL_CONFIG,
            "controller_name": "MEMOIR",
            "endpoint_url": "http://localhost:9005/act",
            "observation_type": "raw",
            "decision_interval_seconds": 5,
            "min_replicas": 1,
            "max_replicas": 8,
            "timeout_ms": 3000,
            "scaling_policy": "step",
        },
    ),
    ControllerDefinition(
        id="offline_rl",
        name="Offline RL Controller",
        kind="rl",
        adapter="external_http",
        observation_input="embedding",
        supported_actions=["scale_up", "scale_down", "maintain", "set_replicas"],
        default_config={
            **DEFAULT_RL_CONFIG,
            "controller_name": "OfflineRL",
            "endpoint_url": "http://localhost:9004/act",
        },
    ),
]


def get_controller(controller_id: str) -> ControllerDefinition | None:
    for item in CONTROLLER_CATALOG:
        if item.id == controller_id:
            return item
    return None
