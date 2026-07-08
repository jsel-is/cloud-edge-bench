"""Tests for utilization-based scaling."""

from __future__ import annotations

from controllers.scaling import (
    desired_replicas_from_utilization,
    resolve_utilization_scaling,
    service_util_pct,
)
from controllers.types import ControllerAction


def test_service_util_pct_reads_metadata() -> None:
    observation = {
        "metadata": {
            "services": [
                {"name": "frontend", "cpu_pct": 40.0, "memory_pct": 85.0},
            ]
        }
    }
    assert service_util_pct(observation, "frontend") == 85.0
    assert service_util_pct(observation, "missing") == 0.0


def test_desired_replicas_scales_with_utilization() -> None:
    # 3 replicas at 90% util with 30% target → ~9, clamped to K=8
    assert desired_replicas_from_utilization(3, 90.0, 30.0, 1, 8) == 8
    # 4 replicas at 25% util with 50% target → 2
    assert desired_replicas_from_utilization(4, 25.0, 50.0, 1, 10) == 2
    # low util → min
    assert desired_replicas_from_utilization(5, 5.0, 70.0, 1, 10) == 1


def test_resolve_utilization_scale_up_jumps_to_desired() -> None:
    action = ControllerAction("scale_up", "frontend")
    new_count, effective = resolve_utilization_scaling(action, 2, 90.0, 30.0, 1, 10)
    assert effective == "set_replicas"
    assert new_count > 2


def test_resolve_utilization_maintain_holds() -> None:
    action = ControllerAction("maintain", "frontend")
    new_count, effective = resolve_utilization_scaling(action, 3, 90.0, 30.0, 1, 10)
    assert effective == "maintain"
    assert new_count == 3


def test_resolve_utilization_scale_down_when_util_low() -> None:
    action = ControllerAction("scale_down", "frontend")
    new_count, effective = resolve_utilization_scaling(action, 6, 20.0, 70.0, 1, 10)
    assert effective == "set_replicas"
    assert new_count < 6
