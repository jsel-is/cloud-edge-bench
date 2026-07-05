"""Threshold baseline controller — scale up/down based on SLA metrics."""

from __future__ import annotations

import time
from typing import Any

from controllers.types import ControllerAction, ControllerHealth, Observation


class ThresholdControllerAdapter:
    name = "Threshold Baseline"
    controller_type = "baseline"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._connected = False
        self.latency_threshold_ms = float(config.get("latency_threshold_ms", 300))
        self.success_rate_threshold = float(config.get("success_rate_threshold", 99.0))

    def connect(self) -> bool:
        self._connected = True
        return True

    def health(self) -> ControllerHealth:
        return ControllerHealth(connected=True, status="connected", message="Threshold baseline ready")

    def act(self, observation: Observation) -> ControllerAction:
        services = list(observation.action_space.get("target_services") or ["frontend"])
        target = str(services[0])
        meta = observation.observation.get("metadata") or {}
        sla = meta.get("sla") or {}
        p95 = float(sla.get("p95_latency_ms", 0))
        success = float(sla.get("success_rate", 100))

        if p95 > self.latency_threshold_ms or success < self.success_rate_threshold:
            return ControllerAction(action="scale_up", target_service=target, confidence=0.8)
        if p95 < self.latency_threshold_ms * 0.5:
            return ControllerAction(action="scale_down", target_service=target, confidence=0.6)
        return ControllerAction(action="maintain", target_service=target)

    def shutdown(self) -> None:
        self._connected = False
