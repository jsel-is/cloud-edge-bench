"""Utilization-based replica scaling helpers."""

from __future__ import annotations

from typing import Any

from controllers.types import ControllerAction


def service_util_pct(observation: dict[str, Any], service: str) -> float:
    """Return max(CPU%, memory%) for a service from observation metadata."""
    rows = (observation.get("metadata") or {}).get("services") or []
    for row in rows:
        if not isinstance(row, dict) or str(row.get("name") or "") != service:
            continue
        cpu = float(row.get("cpu_pct", 0) or 0)
        mem = float(row.get("memory_pct", 0) or 0)
        return max(cpu, mem)
    return 0.0


def desired_replicas_from_utilization(
    current: int,
    util_pct: float,
    target_util_pct: float,
    min_r: int,
    max_r: int,
) -> int:
    """
    HPA-style replica target: scale proportionally to utilization vs target.

    desired = round(current * util / target), clamped to [min_r, max_r].
  """
    target = max(1.0, float(target_util_pct))
    base = max(1, int(current))
    if util_pct <= 0:
        return int(min_r)
    ratio = util_pct / target
    desired = max(1, round(base * ratio))
    return int(max(min_r, min(max_r, desired)))


def resolve_utilization_scaling(
    action: ControllerAction,
    current: int,
    util_pct: float,
    target_util_pct: float,
    min_r: int,
    max_r: int,
) -> tuple[int, str]:
    """
    Map agent verb + utilization to a concrete replica count.

    - maintain: hold current replicas
    - scale_up: jump to utilization-derived count when it increases replicas
    - scale_down: jump to utilization-derived count when it decreases replicas
    - set_replicas: honor explicit count from agent (clamped)
    """
    desired = desired_replicas_from_utilization(
        current,
        util_pct,
        target_util_pct,
        min_r,
        max_r,
    )

    if action.action == "maintain":
        return current, "maintain"

    if action.action == "set_replicas":
        if action.replicas is None:
            return current, "maintain"
        clamped = max(min_r, min(max_r, int(action.replicas)))
        if clamped == current:
            return current, "maintain"
        return clamped, "set_replicas"

    if action.action == "scale_up":
        if desired > current:
            return desired, "set_replicas"
        return current, "maintain"

    if action.action == "scale_down":
        if desired < current:
            return desired, "set_replicas"
        return current, "maintain"

    return current, "maintain"
