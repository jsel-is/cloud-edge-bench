"""Kubernetes VPA adapter placeholder."""

from __future__ import annotations

import time
from typing import Any

from controllers.types import ControllerAction, ControllerHealth, Observation


class VPAControllerAdapter:
    name = "Kubernetes VPA"
    controller_type = "kubernetes"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._connected = False
        self._last_latency_ms = 0.0

    def connect(self) -> bool:
        start = time.perf_counter()
        self._last_latency_ms = (time.perf_counter() - start) * 1000
        self._connected = True
        return True

    def health(self) -> ControllerHealth:
        return ControllerHealth(
            connected=self._connected,
            status="connected" if self._connected else "available",
            message="VPA adapter (stub)",
            latency_ms=self._last_latency_ms,
        )

    def act(self, observation: Observation) -> ControllerAction:
        services = observation.action_space.get("target_services") or []
        target = str(services[0]) if services else "frontend"
        return ControllerAction(action="maintain", target_service=target, metadata={"source": "vpa"})

    def shutdown(self) -> None:
        self._connected = False
