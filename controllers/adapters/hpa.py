"""Kubernetes HPA adapter — observes cluster; HPA applies scaling autonomously."""

from __future__ import annotations

import time
from typing import Any

from controllers.types import ControllerAction, ControllerHealth, Observation


class HPAControllerAdapter:
    name = "Kubernetes HPA"
    controller_type = "kubernetes"

    def __init__(self, config: dict[str, Any], k8s_client: Any | None = None) -> None:
        self.config = config
        self._k8s = k8s_client
        self._connected = False
        self._last_latency_ms = 0.0

    def connect(self) -> bool:
        start = time.perf_counter()
        try:
            if self._k8s is None:
                from kubernetes import client, config as k8s_config

                try:
                    k8s_config.load_incluster_config()
                except Exception:  # noqa: BLE001
                    k8s_config.load_kube_config()
                self._k8s = client.AutoscalingV2Api()
            ns = str(self.config.get("target_namespace", "default"))
            self._k8s.list_namespaced_horizontal_pod_autoscaler(namespace=ns, limit=1)
            self._last_latency_ms = (time.perf_counter() - start) * 1000
            self._connected = True
            return True
        except Exception:  # noqa: BLE001
            self._last_latency_ms = (time.perf_counter() - start) * 1000
            self._connected = False
            return False

    def health(self) -> ControllerHealth:
        ok = self.connect()
        return ControllerHealth(
            connected=ok,
            status="connected" if ok else "disconnected",
            message="HPA API reachable" if ok else "Cannot reach Kubernetes HPA API",
            latency_ms=self._last_latency_ms,
        )

    def act(self, observation: Observation) -> ControllerAction:
        services = observation.action_space.get("target_services") or []
        target = str(services[0]) if services else "frontend"
        return ControllerAction(action="maintain", target_service=target, metadata={"source": "hpa"})

    def shutdown(self) -> None:
        self._connected = False
