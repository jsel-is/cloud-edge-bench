"""Cluster workload view: pod-to-service mapping and utilization."""

from __future__ import annotations

import re
import time
from typing import Any

from common.logging import get_logger

logger = get_logger(__name__)


def _parse_cpu(value: str | None) -> float:
    """Parse Kubernetes CPU quantity to cores."""
    if not value:
        return 0.0
    if value.endswith("n"):
        return float(value[:-1]) / 1_000_000_000.0
    if value.endswith("u"):
        return float(value[:-1]) / 1_000_000.0
    if value.endswith("m"):
        return float(value[:-1]) / 1000.0
    return float(value)


def _parse_memory_bytes(value: str | None) -> float:
    """Parse Kubernetes memory quantity to bytes."""
    if not value:
        return 0.0
    if value.endswith("Ki"):
        return float(value[:-2]) * 1024
    if value.endswith("Mi"):
        return float(value[:-2]) * 1024 * 1024
    if value.endswith("Gi"):
        return float(value[:-2]) * 1024 * 1024 * 1024
    return float(value)


def _bytes_to_mb(value: float) -> float:
    return value / (1024 * 1024)


def _pct(used: float, capacity: float) -> float:
    if capacity <= 0:
        return 0.0
    return min(100.0, (used / capacity) * 100.0)


class ClusterWorkloadInspector:
    """Inspect pods, services, placement, and resource utilization."""

    def __init__(self, namespace: str = "cloud-edge-bench") -> None:
        self.namespace = namespace
        self._core: Any = None
        self._custom: Any = None
        self._node_tiers: dict[str, str] = {}

    def _load_clients(self) -> bool:
        if self._core is not None:
            return True
        try:
            from kubernetes import client, config

            try:
                config.load_incluster_config()
            except config.ConfigException:
                config.load_kube_config()
            self._core = client.CoreV1Api()
            self._custom = client.CustomObjectsApi()
            return True
        except Exception as exc:
            logger.warning("k8s_client_unavailable", error=str(exc))
            return False

    def _resolve_service_name(self, pod: Any) -> str:
        labels = pod.metadata.labels or {}
        for key in ("app", "app.kubernetes.io/name", "name"):
            if key in labels:
                return labels[key]
        pod_name = pod.metadata.name or ""
        match = re.match(r"^(.+?)-[a-z0-9]+-[a-z0-9]+$", pod_name)
        if match:
            return match.group(1)
        parts = pod_name.rsplit("-", 2)
        return parts[0] if parts else pod_name

    def _node_tier(self, node_name: str | None) -> str:
        if not node_name:
            return "unknown"
        if node_name in self._node_tiers:
            return self._node_tiers[node_name]
        # k3d naming is authoritative over stale/wrong labels
        if "server" in node_name:
            self._node_tiers[node_name] = "cloud"
            return "cloud"
        if "agent" in node_name:
            self._node_tiers[node_name] = "edge"
            return "edge"
        try:
            node = self._core.read_node(node_name)
            labels = node.metadata.labels or {}
            tier = labels.get("tier") or labels.get("node-role") or "unknown"
            self._node_tiers[node_name] = tier
            return tier
        except Exception:
            return "unknown"

    def _fetch_pod_metrics_k8s(self) -> dict[str, dict[str, float]]:
        """Return pod name -> {cpu_cores, memory_bytes} from metrics-server."""
        metrics: dict[str, dict[str, float]] = {}
        if not self._custom:
            return metrics
        try:
            result = self._custom.list_namespaced_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                namespace=self.namespace,
                plural="pods",
            )
            for item in result.get("items", []):
                pod_name = item["metadata"]["name"]
                cpu_total = 0.0
                mem_total = 0.0
                for container in item.get("containers", []):
                    cpu_total += _parse_cpu(container.get("usage", {}).get("cpu"))
                    mem_total += _parse_memory_bytes(container.get("usage", {}).get("memory"))
                if cpu_total > 0 or mem_total > 0:
                    metrics[pod_name] = {"cpu_cores": cpu_total, "memory_bytes": mem_total}
        except Exception as exc:
            logger.debug("pod_metrics_k8s_unavailable", error=str(exc))
        return metrics

    async def _fetch_pod_metrics_prometheus(self) -> dict[str, dict[str, float]]:
        """Fallback: pod utilization from Prometheus cAdvisor metrics."""
        from telemetry.prometheus_client.client import PrometheusClient

        metrics: dict[str, dict[str, float]] = {}
        client = PrometheusClient()
        ns = self.namespace
        try:
            cpu_results = await client.query(
                f'sum(rate(container_cpu_usage_seconds_total{{namespace="{ns}", '
                f'container!="", container!="POD"}}[2m])) by (pod)'
            )
            for result in cpu_results:
                pod_name = result.get("metric", {}).get("pod")
                if not pod_name:
                    continue
                value = result.get("value", [None, "0"])
                cpu = float(value[1]) if len(value) > 1 else 0.0
                metrics.setdefault(pod_name, {"cpu_cores": 0.0, "memory_bytes": 0.0})
                metrics[pod_name]["cpu_cores"] = cpu

            mem_results = await client.query(
                f'sum(container_memory_working_set_bytes{{namespace="{ns}", '
                f'container!="", container!="POD"}}) by (pod)'
            )
            for result in mem_results:
                pod_name = result.get("metric", {}).get("pod")
                if not pod_name:
                    continue
                value = result.get("value", [None, "0"])
                mem = float(value[1]) if len(value) > 1 else 0.0
                metrics.setdefault(pod_name, {"cpu_cores": 0.0, "memory_bytes": 0.0})
                metrics[pod_name]["memory_bytes"] = mem
        except Exception as exc:
            logger.debug("pod_metrics_prometheus_unavailable", error=str(exc))
        return metrics

    async def _fetch_pod_metrics(self) -> tuple[dict[str, dict[str, float]], str]:
        """Merge metrics-server and Prometheus pod utilization."""
        k8s_metrics = self._fetch_pod_metrics_k8s()
        prom_metrics = await self._fetch_pod_metrics_prometheus()

        merged: dict[str, dict[str, float]] = {}
        all_pods = set(k8s_metrics) | set(prom_metrics)
        for pod in all_pods:
            k8s = k8s_metrics.get(pod, {"cpu_cores": 0.0, "memory_bytes": 0.0})
            prom = prom_metrics.get(pod, {"cpu_cores": 0.0, "memory_bytes": 0.0})
            merged[pod] = {
                "cpu_cores": k8s["cpu_cores"] if k8s["cpu_cores"] > 0 else prom["cpu_cores"],
                "memory_bytes": k8s["memory_bytes"] if k8s["memory_bytes"] > 0 else prom["memory_bytes"],
            }

        if prom_metrics and not k8s_metrics:
            source = "prometheus"
        elif k8s_metrics and prom_metrics:
            source = "metrics-server+prometheus"
        elif k8s_metrics:
            source = "metrics-server"
        elif prom_metrics:
            source = "prometheus"
        else:
            source = "none"
        return merged, source

    def _container_resources(self, pod: Any) -> dict[str, float]:
        cpu_req = cpu_lim = mem_req = mem_lim = 0.0
        for container in pod.spec.containers or []:
            res = container.resources or {}
            req = res.requests or {}
            lim = res.limits or {}
            cpu_req += _parse_cpu(req.get("cpu"))
            cpu_lim += _parse_cpu(lim.get("cpu"))
            mem_req += _parse_memory_bytes(req.get("memory"))
            mem_lim += _parse_memory_bytes(lim.get("memory"))
        return {
            "cpu_request_cores": cpu_req,
            "cpu_limit_cores": cpu_lim or cpu_req,
            "memory_request_bytes": mem_req,
            "memory_limit_bytes": mem_lim or mem_req,
        }

    def _fetch_cluster_nodes(self) -> list[dict[str, str]]:
        """Return all Kubernetes nodes with tier (cloud/edge)."""
        nodes: list[dict[str, str]] = []
        if not self._core:
            return nodes
        try:
            for node in self._core.list_node().items:
                name = node.metadata.name
                nodes.append({"name": name, "tier": self._node_tier(name)})
        except Exception as exc:
            logger.warning("cluster_nodes_fetch_failed", error=str(exc))
        nodes.sort(key=lambda item: item["name"])
        return nodes

    async def get_workload_snapshot(self) -> dict[str, Any]:
        """Build pod/service utilization snapshot."""
        if not self._load_clients():
            return self._demo_snapshot()
        try:
            return await self._build_snapshot()
        except Exception as exc:
            logger.warning("workload_snapshot_failed", error=str(exc))
            demo = self._demo_snapshot()
            demo["note"] = f"Kubernetes query failed: {exc}"
            return demo

    async def _build_snapshot(self) -> dict[str, Any]:
        """Build snapshot from live Kubernetes data."""
        pod_metrics, metrics_source = await self._fetch_pod_metrics()
        pods_raw = self._core.list_namespaced_pod(namespace=self.namespace).items

        pods: list[dict[str, Any]] = []
        service_agg: dict[str, dict[str, Any]] = {}

        for pod in pods_raw:
            if pod.metadata.owner_references:
                owner_kind = pod.metadata.owner_references[0].kind
                if owner_kind == "Job" and "Completed" in (pod.status.phase or ""):
                    continue

            name = pod.metadata.name
            service = self._resolve_service_name(pod)
            node = pod.spec.node_name
            tier = self._node_tier(node)
            phase = pod.status.phase or "Unknown"
            ready = sum(1 for cs in (pod.status.container_statuses or []) if cs.ready)
            total_containers = len(pod.spec.containers or [])

            resources = self._container_resources(pod)
            usage = pod_metrics.get(name, {"cpu_cores": 0.0, "memory_bytes": 0.0})
            cpu_used = usage["cpu_cores"]
            mem_used = usage["memory_bytes"]
            cpu_cap = resources["cpu_limit_cores"] or resources["cpu_request_cores"]
            mem_cap = resources["memory_limit_bytes"] or resources["memory_request_bytes"]

            entry = {
                "pod": name,
                "service": service,
                "node": node or "unscheduled",
                "node_tier": tier,
                "status": phase,
                "ready": f"{ready}/{total_containers}",
                "cpu_cores": round(cpu_used, 4),
                "cpu_limit_cores": round(cpu_cap, 4),
                "cpu_utilization_pct": round(_pct(cpu_used, cpu_cap), 1),
                "memory_mb": round(_bytes_to_mb(mem_used), 1),
                "memory_limit_mb": round(_bytes_to_mb(mem_cap), 1),
                "memory_utilization_pct": round(_pct(mem_used, mem_cap), 1),
            }
            pods.append(entry)

            agg = service_agg.setdefault(
                service,
                {
                    "service": service,
                    "pod_count": 0,
                    "running_pods": 0,
                    "total_cpu_cores": 0.0,
                    "total_memory_mb": 0.0,
                    "cpu_utilization_pct": 0.0,
                    "memory_utilization_pct": 0.0,
                    "nodes": set(),
                    "node_tiers": set(),
                },
            )
            agg["pod_count"] += 1
            if phase == "Running":
                agg["running_pods"] += 1
            agg["total_cpu_cores"] += cpu_used
            agg["total_memory_mb"] += _bytes_to_mb(mem_used)
            agg["cpu_utilization_pct"] += entry["cpu_utilization_pct"]
            agg["memory_utilization_pct"] += entry["memory_utilization_pct"]
            if node:
                agg["nodes"].add(node)
            agg["node_tiers"].add(tier)

        services = []
        for svc in sorted(service_agg.values(), key=lambda x: x["service"]):
            count = max(svc["pod_count"], 1)
            services.append(
                {
                    "service": svc["service"],
                    "pod_count": svc["pod_count"],
                    "running_pods": svc["running_pods"],
                    "total_cpu_cores": round(svc["total_cpu_cores"], 4),
                    "total_memory_mb": round(svc["total_memory_mb"], 1),
                    "avg_cpu_utilization_pct": round(svc["cpu_utilization_pct"] / count, 1),
                    "avg_memory_utilization_pct": round(svc["memory_utilization_pct"] / count, 1),
                    "nodes": sorted(svc["nodes"]),
                    "node_tiers": sorted(svc["node_tiers"]),
                }
            )

        pods.sort(key=lambda p: (p["service"], p["pod"]))
        note = None
        if metrics_source == "none":
            note = (
                "No utilization data. Ensure metrics-server is running and/or "
                "CEB_PROMETHEUS_URL=http://localhost:9090 with make port-forward active."
            )
        return {
            "timestamp": time.time(),
            "namespace": self.namespace,
            "source": "kubernetes",
            "metrics_source": metrics_source,
            "note": note,
            "pod_count": len(pods),
            "cluster_nodes": self._fetch_cluster_nodes(),
            "pods": pods,
            "services": services,
        }

    def _demo_snapshot(self) -> dict[str, Any]:
        """Fallback when Kubernetes is unavailable."""
        demo_pods = [
            {
                "pod": "frontend-demo-abc",
                "service": "frontend",
                "node": "k3d-cloud-edge-bench-agent-0",
                "node_tier": "edge",
                "status": "Running",
                "ready": "1/1",
                "cpu_cores": 0.08,
                "cpu_limit_cores": 0.2,
                "cpu_utilization_pct": 40.0,
                "memory_mb": 52.0,
                "memory_limit_mb": 128.0,
                "memory_utilization_pct": 40.6,
            },
            {
                "pod": "checkoutservice-demo-xyz",
                "service": "checkoutservice",
                "node": "k3d-cloud-edge-bench-server-0",
                "node_tier": "cloud",
                "status": "Running",
                "ready": "1/1",
                "cpu_cores": 0.05,
                "cpu_limit_cores": 0.2,
                "cpu_utilization_pct": 25.0,
                "memory_mb": 41.0,
                "memory_limit_mb": 128.0,
                "memory_utilization_pct": 32.0,
            },
        ]
        return {
            "timestamp": time.time(),
            "namespace": self.namespace,
            "source": "demo",
            "pod_count": len(demo_pods),
            "cluster_nodes": [
                {"name": "k3d-cloud-edge-bench-server-0", "tier": "cloud"},
                {"name": "k3d-cloud-edge-bench-agent-0", "tier": "edge"},
            ],
            "pods": demo_pods,
            "services": [
                {
                    "service": "frontend",
                    "pod_count": 1,
                    "running_pods": 1,
                    "total_cpu_cores": 0.08,
                    "total_memory_mb": 52.0,
                    "avg_cpu_utilization_pct": 40.0,
                    "avg_memory_utilization_pct": 40.6,
                    "nodes": ["k3d-cloud-edge-bench-agent-0"],
                    "node_tiers": ["edge"],
                }
            ],
            "note": "Kubernetes API unavailable — showing demo data. Ensure kubectl context is set.",
        }
