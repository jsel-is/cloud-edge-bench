"""Reward shaping from testbed SLA metrics."""

from __future__ import annotations

from typing import Any


def reward_from_observation(
    observation: dict[str, Any],
    action_idx: int,
    *,
    latency_target_ms: float = 300.0,
) -> float:
    """
    Compute reward from observation metadata emitted by the testbed.

    Encourages high success rate and low latency; small penalty for scaling churn.
    """
    metadata = observation.get("metadata") or {}
    sla = metadata.get("sla") or {}
    success_pct = float(sla.get("success_rate", 100.0))
    p95_ms = float(sla.get("p95_latency_ms", 0.0))

    success_term = success_pct / 100.0
    latency_term = max(0.0, 1.0 - p95_ms / max(latency_target_ms, 1.0))
    churn_penalty = 0.05 if action_idx != 1 else 0.0  # 1 = maintain

    reward = 0.55 * success_term + 0.40 * latency_term - churn_penalty
    return float(max(-1.0, min(1.0, reward)))
