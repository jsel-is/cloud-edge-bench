"""Dashboard snapshot builder for the research monitoring UI."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from graph_builder.topology import GraphBuilder
from storage.metrics import (
    build_node_utilization,
    compute_latency,
    compute_success_rate,
    feature_pct,
    service_metric,
    sla_status,
)
from telemetry.collectors.collector import TelemetryCollector
from telemetry.collectors.workload_view import ClusterWorkloadInspector
from telemetry.schemas.config import load_experiments

ExperimentStatus = Literal["idle", "running", "completed", "failed", "stopped"]
SlaStatus = Literal["healthy", "warning", "critical"]

HISTORY_SECONDS = 300


@dataclass
class DashboardState:
    """Rolling history for latency and success-rate charts."""

    latency_history: deque[dict[str, float]] = field(
        default_factory=lambda: deque(maxlen=HISTORY_SECONDS)
    )
    success_history: deque[dict[str, float]] = field(
        default_factory=lambda: deque(maxlen=HISTORY_SECONDS)
    )
    active_experiment_id: str = "normal"
    active_experiment_status: ExperimentStatus = "idle"


def _build_node_load(
    timestamp: float,
    workloads: dict[str, Any],
    graph_dict: dict[str, Any],
    telemetry: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = build_node_utilization(timestamp, workloads, graph_dict, telemetry)
    cards = []
    for row in rows:
        utilization = max(row["cpu_utilization_pct"], row["memory_utilization_pct"])
        cards.append(
            {
                "name": row["node_name"],
                "tier": row["tier"],
                "cpu_pct": row["cpu_utilization_pct"],
                "memory_pct": row["memory_utilization_pct"],
                "pods": row["pod_count"],
                "network_util_pct": row["network_utilization_pct"],
                "utilization": utilization,
            }
        )
    cards.sort(key=lambda item: item["utilization"], reverse=True)
    return cards


def _build_topology(graph_dict: dict[str, Any], workloads: dict[str, Any]) -> dict[str, Any]:
    """Format graph for React Flow."""
    service_pods: dict[str, int] = {}
    for svc in workloads.get("services", []):
        service_pods[svc["service"]] = svc.get("running_pods", svc.get("pod_count", 0))

    app_metrics = graph_dict.get("metadata", {}).get("app_metrics", {})
    nodes: list[dict[str, Any]] = []
    for node in graph_dict.get("nodes", []):
        node_type = node.get("node_type", "service")
        features = node.get("features", [])
        cpu_pct = feature_pct(features, 0)
        memory_pct = feature_pct(features, 1)
        pods = int(feature_pct(features, 3)) if node_type != "service" else 0
        name = node.get("name", node["id"])
        requests = 0.0
        if node_type == "service":
            pods = service_pods.get(name, pods)
            requests = service_metric(app_metrics, name, "request_rate")
        utilization = max(cpu_pct, memory_pct)
        nodes.append(
            {
                "id": node["id"],
                "label": name,
                "type": node_type,
                "cpu_pct": cpu_pct,
                "memory_pct": memory_pct,
                "pods": pods,
                "requests": round(requests, 2),
                "utilization": utilization,
            }
        )

    edges: list[dict[str, Any]] = []
    for index, edge in enumerate(graph_dict.get("edges", [])):
        edge_features = edge.get("features", [])
        latency_ms = round(edge_features[0] * 100, 1) if edge_features else 0.0
        if latency_ms <= 1.0 and edge_features:
            latency_ms = round(edge_features[0], 1)
        edges.append(
            {
                "id": f"e-{index}",
                "source": edge["source"],
                "target": edge["target"],
                "type": edge.get("edge_type", "network_link"),
                "latency_ms": latency_ms,
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "timestamp": graph_dict.get("timestamp"),
            "cluster": graph_dict.get("metadata", {}).get("cluster"),
        },
    }


def _build_cluster_table(
    workloads: dict[str, Any],
    app_metrics: dict[str, float],
) -> list[dict[str, Any]]:
    """Rows for the live cluster table."""
    namespace = workloads.get("namespace", "cloud-edge-bench")
    rows: list[dict[str, Any]] = []

    pods_by_service: dict[str, list[dict[str, Any]]] = {}
    for pod in workloads.get("pods", []):
        pods_by_service.setdefault(pod["service"], []).append(pod)

    for svc in workloads.get("services", []):
        service = svc["service"]
        pods = pods_by_service.get(service, [])
        nodes = sorted({p.get("node", "unscheduled") for p in pods if p.get("node")})
        node_label = nodes[0] if len(nodes) == 1 else (f"{len(nodes)} nodes" if nodes else "—")
        running = svc.get("running_pods", 0)
        total = svc.get("pod_count", 0)
        status = "Running" if running == total and total > 0 else ("Degraded" if running else "Unknown")
        latency_s = service_metric(app_metrics, service, "latency_p50")
        rows.append(
            {
                "service": service,
                "node": node_label,
                "namespace": namespace,
                "replicas": f"{running}/{total}",
                "cpu_pct": svc.get("avg_cpu_utilization_pct", 0.0),
                "memory_pct": svc.get("avg_memory_utilization_pct", 0.0),
                "requests_per_sec": round(service_metric(app_metrics, service, "request_rate"), 2),
                "latency_ms": round(latency_s * 1000, 1) if latency_s else 0.0,
                "status": status,
            }
        )

    rows.sort(key=lambda row: row["service"])
    return rows


class DashboardService:
    """Collect and format live dashboard snapshots."""

    def __init__(
        self,
        workload_inspector: ClusterWorkloadInspector | None = None,
        state: DashboardState | None = None,
    ) -> None:
        self.workload_inspector = workload_inspector or ClusterWorkloadInspector(namespace="cloud-edge-bench")
        self.state = state or DashboardState()
        self._collector = TelemetryCollector()
        self._builder = GraphBuilder()

    def set_experiment(self, experiment_id: str, status: ExperimentStatus) -> None:
        self.state.active_experiment_id = experiment_id
        self.state.active_experiment_status = status

    async def build_snapshot(self, jobs: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """Build a complete dashboard payload."""
        workloads = await self.workload_inspector.get_workload_snapshot()
        telemetry = await self._collector.collect_all()
        graph = self._builder.build_from_telemetry(telemetry)
        graph_dict = graph.snapshot.to_dict()
        graph_dict["metadata"]["app_metrics"] = telemetry.get("application_metrics", {})

        app_metrics = telemetry.get("application_metrics", {})
        network_metrics = telemetry.get("network_metrics", {})

        latency_now = compute_latency(app_metrics, network_metrics)
        success_now = compute_success_rate(app_metrics, workloads)
        ts = time.time()

        self.state.latency_history.append(
            {
                "t": ts,
                "current": latency_now["current_ms"],
                "mean": latency_now["mean_ms"],
                "p95": latency_now["p95_ms"],
                "p99": latency_now.get("p99_ms", latency_now["p95_ms"]),
            }
        )
        self.state.success_history.append(
            {
                "t": ts,
                "pct": success_now["success_pct"],
                "request_rate": success_now["request_rate"],
            }
        )

        experiment_id, experiment_status = self._resolve_experiment(jobs or {})
        experiments = load_experiments()
        scenario = experiments.experiments.get(experiment_id)
        experiment_name = scenario.name if scenario else experiment_id.replace("_", " ").title()

        return {
            "timestamp": ts,
            "experiment": {
                "id": experiment_id,
                "name": experiment_name,
                "status": experiment_status,
            },
            "topology": _build_topology(graph_dict, workloads),
            "node_load": _build_node_load(ts, workloads, graph_dict, telemetry),
            "latency": {
                **latency_now,
                "history": list(self.state.latency_history),
            },
            "success_rate": {
                "pct": success_now["success_pct"],
                "request_rate": success_now["request_rate"],
                "error_rate": success_now["error_rate_pct"],
                "sla_status": success_now["sla_status"],
                "history": list(self.state.success_history),
            },
            "cluster_table": _build_cluster_table(workloads, app_metrics),
        }

    def _resolve_experiment(self, jobs: dict[str, dict[str, Any]]) -> tuple[str, ExperimentStatus]:
        stopping = [job for job in jobs.values() if job.get("status") == "stopping"]
        if stopping:
            latest = max(stopping, key=lambda job: job.get("started_at", 0))
            return latest.get("experiment_id", self.state.active_experiment_id), "stopped"

        running = [job for job in jobs.values() if job.get("status") == "running"]
        if running:
            latest = max(running, key=lambda job: job.get("started_at", 0))
            return latest.get("experiment_id", self.state.active_experiment_id), "running"

        failed = [job for job in jobs.values() if job.get("status") == "failed"]
        if failed:
            latest = max(failed, key=lambda job: job.get("started_at", 0))
            return latest.get("experiment_id", self.state.active_experiment_id), "failed"

        stopped = [job for job in jobs.values() if job.get("status") == "stopped"]
        if stopped:
            latest = max(stopped, key=lambda job: job.get("started_at", 0))
            return latest.get("experiment_id", self.state.active_experiment_id), "stopped"

        completed = [job for job in jobs.values() if job.get("status") == "completed"]
        if completed:
            latest = max(completed, key=lambda job: job.get("started_at", 0))
            return latest.get("experiment_id", self.state.active_experiment_id), "completed"

        return self.state.active_experiment_id, self.state.active_experiment_status
