"""Mind the Proximity reward — placement cost and node availability bonus."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_reward(
    cpu: float,
    mem: float,
    latency_vector: list[float] | np.ndarray,
    action: int,
    node_metrics: list[dict[str, Any]],
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    bonus_weight: float = 0.2,
) -> float:
    """
    Reward based on:
    - Minimizing CPU, memory, and latency (penalties)
    - Bonus for selecting a node with high free resources
    - No penalty if action is 0 (do nothing)
    """
    norm_cpu = cpu
    norm_mem = mem / 1024
    latency = np.asarray(latency_vector, dtype=np.float64)
    norm_latency = float(np.linalg.norm(latency) / max(len(latency), 1))

    base_penalty = 0.0
    placement_bonus = 0.0

    if action > 0:
        base_penalty = alpha * norm_cpu + beta * norm_mem + gamma * norm_latency

        node_index = action - 1
        if 0 <= node_index < len(node_metrics):
            node = node_metrics[node_index]
            cpu_avail = node["cpu_capacity"] - node["cpu_used"]
            mem_avail = node["mem_capacity"] - node["mem_used"]

            norm_cpu_avail = cpu_avail / node["cpu_capacity"]
            norm_mem_avail = mem_avail / node["mem_capacity"]

            placement_bonus = bonus_weight * (norm_cpu_avail + norm_mem_avail)

    reward = -base_penalty + placement_bonus
    return float(reward)
