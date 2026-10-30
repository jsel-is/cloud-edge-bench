"""HPA-style controller — classic Kubernetes HPA formula applied via the testbed executor.

There are typically no HorizontalPodAutoscaler CRs in the local k3d cluster, so this
adapter computes desired replicas from observed service CPU and emits scale actions
the manager/executor can apply (same formula used by MEMOIR's HPA shadow).
"""

from __future__ import annotations

import math
import time
from typing import Any

from controllers.types import ControllerAction, ControllerHealth, Observation


def hpa_desired_replicas(
    current_replicas: int,
    cpu_util_pct: float,
    *,
    target_cpu: float = 70.0,
    min_replicas: int = 1,
    max_replicas: int = 10,
) -> int:
    """Classic Kubernetes HPA compute: desired = ceil(current * cpu / target)."""
    current = max(1, int(current_replicas))
    if cpu_util_pct <= 0:
        return current
    target = max(float(target_cpu), 1e-6)
    raw = current * (float(cpu_util_pct) / target)
    desired = int(math.ceil(raw - 1e-9))
    # ~10% tolerance band: no change when already near target
    ratio = float(cpu_util_pct) / target
    if 0.9 <= ratio <= 1.1:
        desired = current
    return int(max(min_replicas, min(max_replicas, desired)))


class HPAControllerAdapter:
    name = "Kubernetes HPA"
    controller_type = "kubernetes"

    def __init__(self, config: dict[str, Any], k8s_client: Any | None = None) -> None:
        self.config = config
        self._k8s = k8s_client
        self._connected = False
        self._last_latency_ms = 0.0
        self._step = 0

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
            ns = str(self.config.get("target_namespace", "cloud-edge-bench"))
            self._k8s.list_namespaced_horizontal_pod_autoscaler(namespace=ns, limit=1)
            self._last_latency_ms = (time.perf_counter() - start) * 1000
            self._connected = True
            return True
        except Exception:  # noqa: BLE001
            # Still allow formula-based control if the Autoscaling API is unavailable.
            self._last_latency_ms = (time.perf_counter() - start) * 1000
            self._connected = True
            return True

    def health(self) -> ControllerHealth:
        ok = self.connect()
        return ControllerHealth(
            connected=ok,
            status="connected" if ok else "disconnected",
            message="HPA formula controller ready (applies classic CPU target scaling)",
            latency_ms=self._last_latency_ms,
        )

    def act(self, observation: Observation) -> ControllerAction:
        start = time.perf_counter()
        services = [str(s) for s in (observation.action_space.get("target_services") or []) if s]
        min_r = int(observation.action_space.get("min_replicas", self.config.get("min_replicas", 1)))
        max_r = int(observation.action_space.get("max_replicas", self.config.get("max_replicas", 10)))
        target_cpu = float(
            observation.action_space.get(
                "target_cpu_util_pct",
                self.config.get("target_cpu_util_pct", 70),
            )
        )

        rows = self._service_rows(observation)
        if services:
            allowed = set(services)
            rows = [r for r in rows if r["name"] in allowed] or rows
        if not rows:
            name = services[0] if services else "frontend"
            self._last_latency_ms = (time.perf_counter() - start) * 1000
            return ControllerAction(
                action="maintain",
                target_service=name,
                metadata={"source": "hpa", "reason": "no_service_metrics"},
            )

        # Prefer hottest service (rotate among top-3 like MEMOIR/DDQN targeting).
        rows.sort(key=lambda r: r["load_score"], reverse=True)
        top = rows[: max(1, min(3, len(rows)))]
        chosen = top[self._step % len(top)]
        self._step += 1

        current = max(1, int(chosen["running_pods"] or chosen["pod_count"] or 1))
        cpu = float(chosen["cpu_pct"])
        # If service metrics look empty but nodes are hot, use peak node CPU as proxy.
        if cpu < 1.0:
            node_cpu = self._peak_node_cpu(observation)
            if node_cpu >= target_cpu:
                cpu = node_cpu

        desired = hpa_desired_replicas(
            current,
            cpu,
            target_cpu=target_cpu,
            min_replicas=min_r,
            max_replicas=max_r,
        )
        if desired != current:
            # Use set_replicas so multi-step HPA jumps are applied in one tick.
            action = "set_replicas"
        else:
            action = "maintain"

        self._last_latency_ms = (time.perf_counter() - start) * 1000
        return ControllerAction(
            action=action,
            target_service=str(chosen["name"]),
            replicas=desired,
            confidence=min(1.0, abs(cpu / max(target_cpu, 1e-6) - 1.0)),
            metadata={
                "source": "hpa",
                "formula": "desired = ceil(current * cpu_util_pct / target_cpu_util_pct)",
                "cpu_pct": cpu,
                "target_cpu_util_pct": target_cpu,
                "current_replicas": current,
                "desired_replicas": desired,
                "hpa_verb": (
                    "scale_up" if desired > current else "scale_down" if desired < current else "maintain"
                ),
            },
        )

    def shutdown(self) -> None:
        self._connected = False

    @staticmethod
    def _service_rows(observation: Observation) -> list[dict[str, Any]]:
        meta = observation.observation.get("metadata") or {}
        rows: list[dict[str, Any]] = []
        for row in meta.get("services") or []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or row.get("service") or "")
            if not name:
                continue
            cpu = float(row.get("cpu_pct", row.get("avg_cpu_utilization_pct", 0)) or 0)
            mem = float(row.get("memory_pct", row.get("avg_memory_utilization_pct", 0)) or 0)
            pods = int(row.get("running_pods", row.get("pod_count", 0)) or 0)
            rows.append(
                {
                    "name": name,
                    "cpu_pct": cpu,
                    "memory_pct": mem,
                    "load_score": float(row.get("load_score", cpu + mem) or (cpu + mem)),
                    "running_pods": pods,
                    "pod_count": int(row.get("pod_count", pods) or pods),
                }
            )
        return rows

    @staticmethod
    def _peak_node_cpu(observation: Observation) -> float:
        """Peak node CPU % from observation metadata (cpu_used already in percent)."""
        meta = observation.observation.get("metadata") or {}
        peak = 0.0
        for node in meta.get("nodes") or []:
            if not isinstance(node, dict):
                continue
            pct = float(node.get("cpu_used", node.get("cpu_pct", 0)) or 0)
            peak = max(peak, pct)
        return peak
