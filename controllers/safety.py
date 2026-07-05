"""Safety validation before applying scaling actions."""

from __future__ import annotations

import time
from typing import Any

from controllers.targets import resolve_target_services
from controllers.types import ControllerAction, ValidationResult


class SafetyValidator:
    """Validate scaling actions against cluster constraints."""

    def __init__(self) -> None:
        self._last_action_time: dict[str, float] = {}
        self._active_controller_id: str | None = None

    def set_active_controller(self, controller_id: str | None) -> None:
        self._active_controller_id = controller_id

    def validate(
        self,
        action: ControllerAction,
        config: dict[str, Any],
        workloads: dict[str, Any],
        current_replicas: int,
        resolved_replicas: int,
        requesting_controller_id: str,
        mode: str,
    ) -> ValidationResult:
        namespace = str(config.get("target_namespace", "default"))
        min_replicas = int(config.get("min_replicas", 1))
        max_replicas = int(config.get("max_replicas", 10))
        cooldown = float(config.get("cooldown_seconds", 30))
        allowed_services = resolve_target_services(config, workloads)

        if not action.target_service:
            return ValidationResult(False, "Missing target service")

        if allowed_services and action.target_service not in allowed_services:
            return ValidationResult(False, f"Service {action.target_service} not in controller target scope")

        known_services = {svc["service"] for svc in workloads.get("services", [])}
        if known_services and action.target_service not in known_services:
            return ValidationResult(False, f"Service {action.target_service} does not exist in cluster")

        if workloads.get("namespace") and workloads.get("namespace") != namespace:
            return ValidationResult(False, f"Namespace {namespace} mismatch with cluster view")

        if resolved_replicas < min_replicas or resolved_replicas > max_replicas:
            return ValidationResult(
                False,
                f"Replicas {resolved_replicas} outside bounds [{min_replicas}, {max_replicas}]",
            )

        if action.action == "maintain" and current_replicas == resolved_replicas:
            return ValidationResult(True, "maintain")

        last = self._last_action_time.get(action.target_service, 0)
        if mode == "active" and time.time() - last < cooldown:
            return ValidationResult(False, f"Cooldown active ({cooldown}s) for {action.target_service}")

        if self._active_controller_id and self._active_controller_id != requesting_controller_id:
            return ValidationResult(False, "Another controller is active")

        capacity_ok, capacity_reason = self._check_node_capacity(workloads, resolved_replicas - current_replicas)
        if not capacity_ok:
            return ValidationResult(False, capacity_reason)

        return ValidationResult(True, "")

    def record_applied(self, service: str) -> None:
        self._last_action_time[service] = time.time()

    def reset(self) -> None:
        self._last_action_time.clear()

    def _check_node_capacity(self, workloads: dict[str, Any], delta_replicas: int) -> tuple[bool, str]:
        if delta_replicas <= 0:
            return True, ""
        nodes = workloads.get("nodes") or []
        if not nodes:
            return True, ""
        max_pods = sum(int(n.get("capacity_pods", 50)) for n in nodes)
        current_pods = sum(int(s.get("running_pods", 0)) for s in workloads.get("services", []))
        if current_pods + delta_replicas > max_pods:
            return False, "Insufficient node capacity for additional replicas"
        return True, ""


def resolve_replicas(action: ControllerAction, current: int, min_r: int, max_r: int) -> int:
    """Map action verb to concrete replica count."""
    if action.action == "maintain":
        return current
    if action.action == "scale_up":
        return min(max_r, current + 1)
    if action.action == "scale_down":
        return max(min_r, current - 1)
    if action.action == "set_replicas":
        if action.replicas is None:
            return current
        return max(min_r, min(max_r, int(action.replicas)))
    return current
