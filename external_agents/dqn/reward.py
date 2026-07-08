"""Reward shaping for the external Dueling DDQN agent."""

from __future__ import annotations

from typing import Any

from external_agents.dqn.reward_function import compute_reward

LATENCY_TARGET_MS = 200.0
LATENCY_SLA_WEIGHT = 0.35

# Scaling action indices from external_agents/dqn/server.py ACTION_NAMES
_ACTION_MAINTAIN = 1
_ACTION_SCALE_UP = 2


def _node_metrics_from_observation(observation: dict[str, Any]) -> list[dict[str, float]]:
    metadata = observation.get("metadata") or {}
    nodes = metadata.get("nodes")
    if isinstance(nodes, list) and nodes:
        metrics: list[dict[str, float]] = []
        for node in nodes:
            if not isinstance(node, dict):
                continue
            cpu_capacity = float(node.get("cpu_capacity", 100.0) or 100.0)
            mem_capacity = float(node.get("mem_capacity", 100.0) or 100.0)
            metrics.append(
                {
                    "cpu_capacity": cpu_capacity,
                    "cpu_used": float(node.get("cpu_used", 0.0) or 0.0),
                    "mem_capacity": mem_capacity,
                    "mem_used": float(node.get("mem_used", 0.0) or 0.0),
                }
            )
        if metrics:
            return metrics

    services = metadata.get("services") or []
    if services:
        cpu = sum(float(row.get("cpu_pct", 0.0) or 0.0) for row in services) / len(services)
        mem = sum(float(row.get("memory_pct", 0.0) or 0.0) for row in services) / len(services)
        return [
            {
                "cpu_capacity": 100.0,
                "cpu_used": cpu,
                "mem_capacity": 100.0,
                "mem_used": mem,
            }
        ]

    return [
        {
            "cpu_capacity": 100.0,
            "cpu_used": 0.0,
            "mem_capacity": 100.0,
            "mem_used": 0.0,
        }
    ]


def _extract_cpu_mem_latency(observation: dict[str, Any]) -> tuple[float, float, list[float]]:
    metadata = observation.get("metadata") or {}
    sla = metadata.get("sla") or {}
    p95_ms = float(sla.get("p95_latency_ms", 0.0) or 0.0)

    services = metadata.get("services") or []
    latency_vector = [
        float(row["latency_ms"])
        for row in services
        if isinstance(row, dict) and row.get("latency_ms") is not None
    ]
    if not latency_vector:
        latency_vector = [p95_ms]

    node_metrics = _node_metrics_from_observation(observation)
    cpu = sum(node["cpu_used"] for node in node_metrics) / len(node_metrics)
    mem = sum(node["mem_used"] for node in node_metrics) / len(node_metrics)
    return cpu, mem, latency_vector


def _node_availability(node: dict[str, float]) -> float:
    cpu_capacity = max(node["cpu_capacity"], 1.0)
    mem_capacity = max(node["mem_capacity"], 1.0)
    cpu_avail = (cpu_capacity - node["cpu_used"]) / cpu_capacity
    mem_avail = (mem_capacity - node["mem_used"]) / mem_capacity
    return cpu_avail + mem_avail


def _peak_latency_ms(latency_vector: list[float]) -> float:
    return max(latency_vector) if latency_vector else 0.0


def _latency_sla_term(
    latency_ms: float,
    *,
    target_ms: float = LATENCY_TARGET_MS,
    weight: float = LATENCY_SLA_WEIGHT,
) -> float:
    """Reward low latency and penalize p95 above the SLA target (200 ms by default)."""
    if latency_ms <= 0:
        return 0.0
    if latency_ms <= target_ms:
        return weight * (1.0 - latency_ms / target_ms)
    excess_ratio = (latency_ms - target_ms) / target_ms
    return -weight * min(2.0, excess_ratio)


def _scaling_to_placement_action(action_idx: int, node_metrics: list[dict[str, float]]) -> int:
    """Map scaling actions to placement-style actions for compute_reward."""
    if action_idx == _ACTION_MAINTAIN:
        return 0
    if not node_metrics:
        return 1
    if action_idx == _ACTION_SCALE_UP:
        best_node = max(range(len(node_metrics)), key=lambda idx: _node_availability(node_metrics[idx]))
        return best_node + 1
    return 1


def reward_from_observation(
    observation: dict[str, Any],
    action_idx: int,
    *,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    bonus_weight: float = 0.2,
    latency_target_ms: float = LATENCY_TARGET_MS,
) -> float:
    """
    Compute reward from a controller observation payload.

    Uses the Mind the Proximity ``compute_reward`` formulation plus a latency SLA
    term that always applies (target: 200 ms p95). CPU/memory inputs are
    utilization percentages (0–100).
    """
    node_metrics = _node_metrics_from_observation(observation)
    cpu_pct, mem_pct, latency_vector = _extract_cpu_mem_latency(observation)
    placement_action = _scaling_to_placement_action(action_idx, node_metrics)
    peak_ms = _peak_latency_ms(latency_vector)

    cpu = cpu_pct / 100.0
    mem = (mem_pct / 100.0) * 1024.0
    latency = [value / latency_target_ms for value in latency_vector]

    base = compute_reward(
        cpu,
        mem,
        latency,
        placement_action,
        node_metrics,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        bonus_weight=bonus_weight,
    )
    return base + _latency_sla_term(peak_ms, target_ms=latency_target_ms)
