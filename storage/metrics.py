"""Extract experiment and dashboard metrics from telemetry and workloads."""

from __future__ import annotations

import json
import re
import statistics
from typing import Any, Literal

SlaStatus = Literal["healthy", "warning", "critical"]


def sla_status(success_pct: float) -> SlaStatus:
    if success_pct > 99.0:
        return "healthy"
    if success_pct >= 95.0:
        return "warning"
    return "critical"


def feature_pct(features: list[float], index: int) -> float:
    if len(features) <= index:
        return 0.0
    value = features[index]
    if value <= 1.0:
        return round(value * 100, 1)
    return round(value, 1)


def service_metric(metrics: dict[str, float], service: str, name: str) -> float:
    for key, value in metrics.items():
        if key.startswith(f"{service}:") and key.endswith(f":{name}"):
            return value
        if key == f"{service}:{name}":
            return value
        if key.startswith(f"{service}:") and name in key:
            return value
    # OpenTelemetry service_name labels
    for suffix in (name, f"otel_http_{name}", f"otel_rpc_{name}", "probe_latency_ms"):
        direct = metrics.get(f"{service}:{suffix}")
        if direct is not None:
            return direct
    direct = metrics.get(f"{service}:{name}")
    if direct is not None:
        return direct
    return metrics.get(name, 0.0)


def normalize_node_key(node_name: str) -> str:
    if "server" in node_name:
        return "cloud-1"
    match = re.search(r"agent-(\d+)", node_name)
    if match:
        return f"edge-{int(match.group(1)) + 1}"
    return node_name


def build_node_utilization(
    timestamp: float,
    workloads: dict[str, Any],
    graph_dict: dict[str, Any],
    telemetry: dict[str, Any],
) -> list[dict[str, Any]]:
    """Node utilization rows for CSV export."""
    node_metrics = telemetry.get("node_metrics", {})
    network_metrics = telemetry.get("network_metrics", {})
    pods = workloads.get("pods", [])

    by_node: dict[str, dict[str, Any]] = {}
    for cluster_node in workloads.get("cluster_nodes", []):
        name = cluster_node.get("name")
        if not name:
            continue
        by_node[name] = {
            "name": name,
            "tier": cluster_node.get("tier", "unknown"),
            "cpu_pct": 0.0,
            "memory_pct": 0.0,
            "pods": 0,
            "network_util_pct": 0.0,
            "cpu_samples": [],
            "memory_samples": [],
        }

    for pod in pods:
        node = pod.get("node") or "unscheduled"
        if node == "unscheduled":
            continue
        entry = by_node.setdefault(
            node,
            {
                "name": node,
                "tier": pod.get("node_tier", "unknown"),
                "cpu_pct": 0.0,
                "memory_pct": 0.0,
                "pods": 0,
                "network_util_pct": 0.0,
                "cpu_samples": [],
                "memory_samples": [],
            },
        )
        entry["pods"] += 1
        entry["cpu_samples"].append(float(pod.get("cpu_utilization_pct", 0.0)))
        entry["memory_samples"].append(float(pod.get("memory_utilization_pct", 0.0)))

    graph_nodes = {
        n.get("name", ""): n for n in graph_dict.get("nodes", []) if n.get("node_type") != "service"
    }
    for node_name, entry in by_node.items():
        graph_key = normalize_node_key(node_name)
        graph_node = graph_nodes.get(graph_key) or graph_nodes.get(node_name.split(".")[0])
        if graph_node:
            entry["cpu_pct"] = feature_pct(graph_node.get("features", []), 0)
            entry["memory_pct"] = feature_pct(graph_node.get("features", []), 1)
        elif entry["cpu_samples"]:
            entry["cpu_pct"] = round(sum(entry["cpu_samples"]) / len(entry["cpu_samples"]), 1)
            entry["memory_pct"] = round(sum(entry["memory_samples"]) / len(entry["memory_samples"]), 1)

        rx = network_metrics.get(f"{graph_key}:rx_bandwidth_mbps", 0.0)
        tx = network_metrics.get(f"{graph_key}:tx_bandwidth_mbps", 0.0)
        entry["network_util_pct"] = round(min(100.0, (rx + tx) / 10.0), 1)

    if not by_node:
        for node in graph_dict.get("nodes", []):
            if node.get("node_type") == "service":
                continue
            features = node.get("features", [])
            by_node[node.get("name", node["id"])] = {
                "name": node.get("name", node["id"]),
                "tier": node.get("node_type", "unknown"),
                "cpu_pct": feature_pct(features, 0),
                "memory_pct": feature_pct(features, 1),
                "pods": int(feature_pct(features, 3) if len(features) > 3 else 0),
                "network_util_pct": round(feature_pct(features, 6) + feature_pct(features, 7), 1),
            }

    rows: list[dict[str, Any]] = []
    for entry in by_node.values():
        rows.append(
            {
                "timestamp": timestamp,
                "node_name": entry["name"],
                "tier": entry["tier"],
                "cpu_utilization_pct": entry["cpu_pct"],
                "memory_utilization_pct": entry["memory_pct"],
                "network_utilization_pct": entry["network_util_pct"],
                "pod_count": entry["pods"],
            }
        )
    rows.sort(key=lambda row: row["node_name"])
    return rows


def summarize_cluster_utilization(node_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate node utilization rows into cluster-level metrics."""
    if not node_rows:
        return {
            "cluster_cpu_avg_pct": 0.0,
            "cluster_memory_avg_pct": 0.0,
            "cluster_network_avg_pct": 0.0,
            "cluster_peak_util_pct": 0.0,
            "node_count": 0,
            "node_utilization_json": "[]",
        }

    cpu_vals = [float(row["cpu_utilization_pct"]) for row in node_rows]
    mem_vals = [float(row["memory_utilization_pct"]) for row in node_rows]
    net_vals = [float(row["network_utilization_pct"]) for row in node_rows]
    peak_vals = [
        max(float(row["cpu_utilization_pct"]), float(row["memory_utilization_pct"]))
        for row in node_rows
    ]
    compact_nodes = [
        {
            "name": row["node_name"],
            "tier": row["tier"],
            "cpu_pct": row["cpu_utilization_pct"],
            "memory_pct": row["memory_utilization_pct"],
            "network_util_pct": row["network_utilization_pct"],
            "utilization": max(row["cpu_utilization_pct"], row["memory_utilization_pct"]),
            "pods": row["pod_count"],
        }
        for row in node_rows
    ]
    return {
        "cluster_cpu_avg_pct": round(sum(cpu_vals) / len(cpu_vals), 1),
        "cluster_memory_avg_pct": round(sum(mem_vals) / len(mem_vals), 1),
        "cluster_network_avg_pct": round(sum(net_vals) / len(net_vals), 1),
        "cluster_peak_util_pct": round(max(peak_vals), 1),
        "node_count": len(node_rows),
        "node_utilization_json": json.dumps(compact_nodes, separators=(",", ":")),
    }


def build_replica_utilization(
    timestamp: float,
    workloads: dict[str, Any],
) -> list[dict[str, Any]]:
    """Replica/service utilization rows for CSV export."""
    namespace = workloads.get("namespace", "cloud-edge-bench")
    pods_by_service: dict[str, list[dict[str, Any]]] = {}
    for pod in workloads.get("pods", []):
        pods_by_service.setdefault(pod["service"], []).append(pod)

    rows: list[dict[str, Any]] = []
    for svc in workloads.get("services", []):
        service = svc["service"]
        pods = pods_by_service.get(service, [])
        nodes = sorted({p.get("node", "unscheduled") for p in pods if p.get("node")})
        node_label = nodes[0] if len(nodes) == 1 else (f"{len(nodes)} nodes" if nodes else "unscheduled")
        rows.append(
            {
                "timestamp": timestamp,
                "service": service,
                "namespace": namespace,
                "node": node_label,
                "running_replicas": svc.get("running_pods", 0),
                "total_replicas": svc.get("pod_count", 0),
                "cpu_utilization_pct": svc.get("avg_cpu_utilization_pct", 0.0),
                "memory_utilization_pct": svc.get("avg_memory_utilization_pct", 0.0),
            }
        )
    rows.sort(key=lambda row: row["service"])
    return rows


def percentile_ms(samples_ms: list[float], q: float) -> float:
    """Linear-interpolation percentile for latency samples in milliseconds."""
    if not samples_ms:
        return 0.0
    if len(samples_ms) == 1:
        return float(samples_ms[0])
    ordered = sorted(float(x) for x in samples_ms)
    q = min(1.0, max(0.0, float(q)))
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _to_ms(value: float, *, assume_seconds_if_small: bool = True) -> float:
    if assume_seconds_if_small and 0 < value < 20:
        return float(value) * 1000.0
    return float(value)


def compute_latency(
    app_metrics: dict[str, float],
    network_metrics: dict[str, float],
    request_latencies_ms: list[float] | None = None,
) -> dict[str, float | bool | str]:
    """Compute current/mean/p95/p99 latency.

    Preference order:
    1. Raw HTTP request latencies from the traffic generator (true p95)
    2. Explicit Prometheus percentile series (latency_p95 / latency_p50)
    3. Probe / network RTT samples (percentile over those raw values)
    """
    raw_requests = [float(x) for x in (request_latencies_ms or []) if x is not None and float(x) >= 0]
    if raw_requests:
        return {
            "current_ms": round(raw_requests[-1], 1),
            "mean_ms": round(statistics.mean(raw_requests), 1),
            "p95_ms": round(percentile_ms(raw_requests, 0.95), 1),
            "p99_ms": round(percentile_ms(raw_requests, 0.99), 1),
            "available": True,
            "source": "traffic_generator",
            "sample_count": len(raw_requests),
        }

    prom = _collect_prometheus_latency_ms(app_metrics)
    if prom["p95"] or prom["p50"] or prom["p99"]:
        p50_vals = prom["p50"]
        p95_vals = prom["p95"] or p50_vals
        p99_vals = prom["p99"] or p95_vals
        mean_vals = p50_vals or p95_vals
        current_vals = p50_vals or p95_vals
        return {
            "current_ms": round(statistics.mean(current_vals), 1) if current_vals else 0.0,
            "mean_ms": round(statistics.mean(mean_vals), 1) if mean_vals else 0.0,
            "p95_ms": round(max(p95_vals), 1) if p95_vals else 0.0,
            "p99_ms": round(max(p99_vals), 1) if p99_vals else 0.0,
            "available": True,
            "source": "prometheus",
            "sample_count": len(p95_vals) + len(p50_vals) + len(p99_vals),
        }

    latencies_ms = _collect_raw_latency_samples_ms(app_metrics, network_metrics)
    if not latencies_ms:
        return {
            "current_ms": 0.0,
            "mean_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "available": False,
            "source": "unavailable",
            "sample_count": 0,
        }

    return {
        "current_ms": round(latencies_ms[-1], 1),
        "mean_ms": round(statistics.mean(latencies_ms), 1),
        "p95_ms": round(percentile_ms(latencies_ms, 0.95), 1),
        "p99_ms": round(percentile_ms(latencies_ms, 0.99), 1),
        "available": True,
        "source": _latency_source(app_metrics, network_metrics),
        "sample_count": len(latencies_ms),
    }


def _collect_prometheus_latency_ms(app_metrics: dict[str, float]) -> dict[str, list[float]]:
    """Collect explicit Prometheus percentile gauges, converted to ms."""
    buckets: dict[str, list[float]] = {"p50": [], "p95": [], "p99": []}
    for key, value in app_metrics.items():
        if value is None or float(value) <= 0:
            continue
        value_f = float(value)
        if "latency_p95" in key or key.endswith(":p95"):
            buckets["p95"].append(_to_ms(value_f))
        elif "latency_p99" in key or key.endswith(":p99"):
            buckets["p99"].append(_to_ms(value_f))
        elif "latency_p50" in key or key.endswith(":p50"):
            buckets["p50"].append(_to_ms(value_f))
        elif "otel_http_latency" in key or "otel_rpc_latency" in key:
            # OTel summary/histogram exports are treated as mean-ish samples.
            buckets["p50"].append(_to_ms(value_f))
    return buckets


def _collect_raw_latency_samples_ms(
    app_metrics: dict[str, float],
    network_metrics: dict[str, float],
) -> list[float]:
    """Gather raw (non-percentile-aggregate) latency samples in milliseconds."""
    latencies_ms: list[float] = []

    for key, value in app_metrics.items():
        if value is None or float(value) <= 0:
            continue
        if "probe_latency" in key or (key.endswith("_ms") and "latency" in key):
            # Skip already-aggregated percentile keys.
            if any(tok in key for tok in ("latency_p50", "latency_p95", "latency_p99", ":p50", ":p95", ":p99")):
                continue
            latencies_ms.append(_to_ms(float(value), assume_seconds_if_small=False))

    for key, value in network_metrics.items():
        if value is None or float(value) <= 0:
            continue
        if ":latency_ms" in key:
            latencies_ms.append(float(value))

    return latencies_ms


# Back-compat alias used by tests/importers.
def _collect_latency_samples_ms(
    app_metrics: dict[str, float],
    network_metrics: dict[str, float],
) -> list[float]:
    prom = _collect_prometheus_latency_ms(app_metrics)
    combined = list(prom["p50"]) + list(prom["p95"]) + list(prom["p99"])
    combined.extend(_collect_raw_latency_samples_ms(app_metrics, network_metrics))
    combined.sort()
    return combined


def _latency_source(app_metrics: dict[str, float], network_metrics: dict[str, float]) -> str:
    has_prom = any(
        marker in key
        for key in app_metrics
        for marker in ("latency_p50", "latency_p95", "latency_p99", "otel_http_latency", "otel_rpc_latency")
    )
    if has_prom:
        return "prometheus"
    if any("probe_latency" in key for key in app_metrics):
        return "probe"
    if any(":latency_ms" in key for key in network_metrics):
        return "network"
    return "unavailable"


def compute_success_rate(
    app_metrics: dict[str, float],
    workloads: dict[str, Any],
) -> dict[str, float | str]:
    error_rates: list[float] = []
    request_rates: list[float] = []
    for key, value in app_metrics.items():
        if "error_rate" in key:
            error_rates.append(max(0.0, min(1.0, value)))
        if "request_rate" in key and value > 0:
            request_rates.append(value)

    if error_rates:
        error_rate = sum(error_rates) / len(error_rates)
    else:
        running = sum(s.get("running_pods", 0) for s in workloads.get("services", []))
        total = sum(s.get("pod_count", 0) for s in workloads.get("services", []))
        error_rate = 0.0 if total == 0 or running == total else 0.02

    request_rate = sum(request_rates) if request_rates else float(len(workloads.get("services", [])))
    success_pct = round(max(0.0, (1.0 - error_rate) * 100), 2)
    return {
        "success_pct": success_pct,
        "request_rate": round(request_rate, 2),
        "error_rate_pct": round(error_rate * 100, 2),
        "sla_status": sla_status(success_pct),
    }


def extract_experiment_sample(
    timestamp: float,
    telemetry: dict[str, Any],
    workloads: dict[str, Any],
    graph_dict: dict[str, Any],
    request_latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Build all metric rows for one experiment sample."""
    app_metrics = telemetry.get("application_metrics", {})
    network_metrics = telemetry.get("network_metrics", {})
    latency = compute_latency(
        app_metrics,
        network_metrics,
        request_latencies_ms=request_latencies_ms,
    )
    success = compute_success_rate(app_metrics, workloads)

    service_latency_rows: list[dict[str, Any]] = []
    for svc in workloads.get("services", []):
        service = svc["service"]
        latency_s = service_metric(app_metrics, service, "latency_p50")
        if not latency_s:
            probe_ms = service_metric(app_metrics, service, "probe_latency_ms")
            latency_ms = probe_ms if probe_ms else 0.0
        else:
            latency_ms = round(latency_s * 1000, 1) if latency_s < 20 else round(latency_s, 1)
        service_latency_rows.append(
            {
                "timestamp": timestamp,
                "service": service,
                "latency_ms": latency_ms,
                "requests_per_sec": round(service_metric(app_metrics, service, "request_rate"), 2),
            }
        )

    return {
        "node_utilization": build_node_utilization(timestamp, workloads, graph_dict, telemetry),
        "replica_utilization": build_replica_utilization(timestamp, workloads),
        "latency": {
            "timestamp": timestamp,
            "mean_ms": latency["mean_ms"],
            "p95_ms": latency["p95_ms"],
            "current_ms": latency["current_ms"],
        },
        "service_latency": service_latency_rows,
        "success_rate": {
            "timestamp": timestamp,
            "success_pct": success["success_pct"],
            "error_rate_pct": success["error_rate_pct"],
            "request_rate": success["request_rate"],
            "sla_status": success["sla_status"],
        },
        "sample_summary": {
            "timestamp": timestamp,
            "mean_latency_ms": latency["mean_ms"],
            "p95_latency_ms": latency["p95_ms"],
            "success_pct": success["success_pct"],
        },
    }
