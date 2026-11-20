"""Read-only physical resource and endpoint telemetry for replica outcome studies.

No actuator is imported. Missing API/Prometheus data is recorded as unknown.
Kubernetes allocatable capacity is scheduler capacity, not independent hardware
capacity (in particular, k3d nodes can share a physical host).
"""

from __future__ import annotations

import asyncio
import json
import hashlib
import time
import uuid
from collections import Counter, defaultdict
from typing import Any

from .schema import number


def quantity(value: Any, scale: float = 1.0) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        from kubernetes.utils.quantity import parse_quantity

        return number(float(parse_quantity(value)) * scale)
    except (TypeError, ValueError, ArithmeticError):
        return None


def container_allocation(pod) -> dict:
    """Sum app containers, account for ordinary init maxima and pod overhead.

    Native sidecars and pod-level resource budgets require different scheduler
    accounting, so their reservation is left unknown instead of underestimated.
    An absent request in a successfully read API spec is a known unset (zero);
    an absent limit remains unknown/unbounded and is never replaced by a request.
    """
    result = {}
    unsupported = bool(getattr(pod.spec, "resources", None)) or any(
        getattr(c, "restart_policy", None) == "Always"
        for c in (pod.spec.init_containers or [])
    )
    for resource, unit, scale in (
        ("cpu", "millicores", 1000),
        ("memory", "mib", 1 / 1024**2),
    ):
        for allocation in ("request", "limit"):
            values = []
            for container in pod.spec.containers or []:
                resources = container.resources
                mapping = getattr(resources, allocation + "s", None) or {}
                values.append(
                    quantity(
                        mapping.get(resource, "0" if allocation == "request" else None),
                        scale,
                    )
                )
            value = (
                sum(values) if values and all(v is not None for v in values) else None
            )
            if allocation == "request":
                inits = []
                for container in pod.spec.init_containers or []:
                    mapping = getattr(container.resources, "requests", None) or {}
                    inits.append(quantity(mapping.get(resource, "0"), scale))
                overhead = quantity((pod.spec.overhead or {}).get(resource, "0"), scale)
                if (
                    unsupported
                    or value is None
                    or overhead is None
                    or any(v is None for v in inits)
                ):
                    value = None
                else:
                    value = max([value, *inits]) + overhead
            result[f"{resource}_{allocation}_{unit}"] = value
    return result


def pod_service(pod) -> str:
    labels = pod.metadata.labels or {}
    for key in ("app", "app.kubernetes.io/name", "name"):
        if labels.get(key):
            return labels[key]
    return ""  # no guessed service identity in training snapshots


class KubernetesResources:
    def __init__(self, core, custom, apps, namespace: str):
        self.core, self.custom, self.apps, self.namespace = (
            core,
            custom,
            apps,
            namespace,
        )

    def read(self) -> dict:
        timeout = (2, 5)
        errors = []
        nodes = self.core.list_node(_request_timeout=timeout).items
        # Reservation headroom needs all namespaces, not just application pods.
        pods = self.core.list_pod_for_all_namespaces(_request_timeout=timeout).items
        deployments = self.apps.list_namespaced_deployment(
            self.namespace, _request_timeout=timeout
        ).items
        metrics = {}
        for kind in ("pods", "nodes"):
            try:
                metrics[kind] = self.custom.list_cluster_custom_object(
                    "metrics.k8s.io",
                    "v1beta1",
                    kind,
                    _request_timeout=timeout,
                ).get("items", [])
            except Exception as exc:
                errors.append(f"metrics_{kind}: {type(exc).__name__}")
                metrics[kind] = []
        pod_usage = {}
        for item in metrics["pods"]:
            containers = item.get("containers", [])
            usage = {}
            for resource, unit, scale in (
                ("cpu", "millicores", 1000),
                ("memory", "mib", 1 / 1024**2),
            ):
                values = [
                    quantity(c.get("usage", {}).get(resource), scale)
                    for c in containers
                ]
                usage[f"{resource}_usage_{unit}"] = (
                    sum(values)
                    if values and all(v is not None for v in values)
                    else None
                )
            pod_usage[(item["metadata"]["namespace"], item["metadata"]["name"])] = usage
        active = [p for p in pods if p.status.phase not in ("Succeeded", "Failed")]
        allocations = {p.metadata.uid: container_allocation(p) for p in active}
        node_usage = {
            n["metadata"]["name"]: n.get("usage", {}) for n in metrics["nodes"]
        }
        node_rows = []
        for node in nodes:
            name = node.metadata.name
            placed = [p for p in active if p.spec.node_name == name]
            row = {"name": name}
            for resource, unit, scale in (
                ("cpu", "millicores", 1000),
                ("memory", "mib", 1 / 1024**2),
            ):
                cap = quantity((node.status.allocatable or {}).get(resource), scale)
                reserved = [
                    allocations[p.metadata.uid][f"{resource}_request_{unit}"]
                    for p in placed
                ]
                usage = quantity(node_usage.get(name, {}).get(resource), scale)
                row[f"allocatable_{resource}_{unit}"] = cap
                row[f"{resource}_headroom_{unit}"] = (
                    max(0, cap - sum(reserved))
                    if cap is not None and all(v is not None for v in reserved)
                    else None
                )
                row[f"{resource}_usage_headroom_{unit}"] = (
                    max(0, cap - usage)
                    if cap is not None and usage is not None
                    else None
                )
            node_rows.append(row)
        groups = defaultdict(list)
        for pod in active:
            if pod.metadata.namespace == self.namespace and pod_service(pod):
                groups[pod_service(pod)].append(pod)
        services = []
        for name, members in sorted(groups.items()):
            running = [p for p in members if p.status.phase == "Running"]
            row = {
                "name": name,
                "replicas": len(running),
                "placement_counts": dict(
                    Counter(p.spec.node_name for p in running if p.spec.node_name)
                ),
                "eligible_nodes": [],
            }  # full scheduling constraints are not inferred
            for key in (
                "cpu_request_millicores",
                "cpu_limit_millicores",
                "memory_request_mib",
                "memory_limit_mib",
            ):
                values = [allocations[p.metadata.uid][key] for p in members]
                row[key] = (
                    values[0]
                    if values
                    and values[0] is not None
                    and all(v == values[0] for v in values)
                    else None
                )
            for key in ("cpu_usage_millicores", "memory_usage_mib"):
                values = [
                    pod_usage.get((p.metadata.namespace, p.metadata.name), {}).get(key)
                    for p in running
                ]
                # Expose max per-replica usage, never pretend it is an average
                # guarantee for every pod. Resource decreases remain conservative.
                row[key] = (
                    max(values)
                    if values and all(v is not None for v in values)
                    else None
                )
            services.append(row)
        deployment_rows = []
        for dep in deployments:
            deployment_rows.append(
                {
                    "name": dep.metadata.name,
                    "namespace": self.namespace,
                    "uid": dep.metadata.uid,
                    "generation": dep.metadata.generation,
                    "observed_generation": dep.status.observed_generation,
                    "resource_version": dep.metadata.resource_version,
                    "desired_replicas": dep.spec.replicas,
                    "ready_replicas": dep.status.ready_replicas,
                    "updated_replicas": dep.status.updated_replicas,
                    "available_replicas": dep.status.available_replicas,
                    "template_resources": [
                        c.resources.to_dict() if c.resources else {}
                        for c in dep.spec.template.spec.containers
                    ],
                    "template_fingerprint": hashlib.sha256(
                        json.dumps(
                            dep.spec.template.to_dict(),
                            sort_keys=True,
                            default=str,
                        ).encode()
                    ).hexdigest(),
                }
            )
        return {
            "services": services,
            "nodes": node_rows,
            "deployments": deployment_rows,
            "pod_identity": [
                {
                    "pod": p.metadata.name,
                    "service": pod_service(p),
                    "uid": p.metadata.uid,
                    "namespace": p.metadata.namespace,
                }
                for p in active
                if p.metadata.namespace == self.namespace
            ],
            "resource_errors": errors,
            "resource_observed_at": time.time(),
            "resource_source": "kubernetes_api_and_metrics_server",
        }


class KubernetesPrometheus:
    """Read Prometheus through a Kubernetes service proxy; no port-forward process."""

    def __init__(self, api_client, namespace: str, service: str):
        self.api_client, self.namespace, self.service = api_client, namespace, service

    async def query(self, expression: str) -> list[dict]:
        def request():
            path = f"/api/v1/namespaces/{self.namespace}/services/{self.service}/proxy/api/v1/query"
            response = self.api_client.call_api(
                path,
                "GET",
                query_params=[("query", expression)],
                auth_settings=["BearerToken"],
                _preload_content=False,
                _return_http_data_only=True,
                _request_timeout=(2, 5),
            )
            try:
                data = json.loads(response.data)
            finally:
                response.release_conn()
            if data.get("status") != "success":
                raise ValueError("Prometheus query failed")
            return data.get("data", {}).get("result", [])

        return await asyncio.to_thread(request)


def scalar(rows: list[dict]) -> tuple[float, float] | None:
    if len(rows) != 1:
        return None
    value = rows[0].get("value", [])
    if len(value) != 2 or number(value[0]) is None or number(value[1]) is None:
        return None
    return float(value[0]), float(value[1])


class CompleteObservationCollector:
    def __init__(
        self,
        resources: KubernetesResources,
        prometheus,
        *,
        endpoint_service: str,
        sla_threshold_ms: float,
        window_seconds: int = 60,
        min_requests: int = 20,
        raw_endpoint_provider=None,
    ):
        if (
            number(sla_threshold_ms, minimum=1e-9) is None
            or window_seconds < 1
            or min_requests < 1
        ):
            raise ValueError(
                "Positive SLA, measurement window and minimum request count required"
            )
        self.resources, self.prometheus = resources, prometheus
        self.endpoint_service, self.sla = endpoint_service, sla_threshold_ms
        self.window, self.min_requests = window_seconds, min_requests
        self.raw_endpoint_provider = raw_endpoint_provider

    async def collect(self) -> dict:
        result = await asyncio.to_thread(self.resources.read)
        namespace = self.resources.namespace
        # JSON quoting is valid PromQL string quoting, not shell interpolation.
        ns, endpoint = json.dumps(namespace), json.dumps(self.endpoint_service)
        window = f"{self.window}s"
        errors = []

        async def query(expression):
            try:
                return await self.prometheus.query(expression)
            except Exception as exc:
                errors.append(f"prometheus: {type(exc).__name__}: {expression}")
                return []

        histograms = [
            ("http_request_duration_seconds", f"namespace={ns},service={endpoint}"),
            (
                "http_server_request_duration_seconds",
                f"namespace={ns},service_name={endpoint}",
            ),
        ]
        endpoint_measurement = None
        for metric, selector in histograms:
            p95_rows, count_rows = await asyncio.gather(
                query(
                    f"histogram_quantile(0.95, sum by (le) (rate({metric}_bucket{{{selector}}}[{window}])))"
                ),
                query(f"sum(increase({metric}_count{{{selector}}}[{window}]))"),
            )
            p95, count = scalar(p95_rows), scalar(count_rows)
            if (
                p95
                and count
                and count[1] >= self.min_requests
                and abs(p95[0] - count[0]) <= 5
            ):
                endpoint_measurement = {
                    "measurement_id": uuid.uuid4().hex,
                    "endpoint_service": self.endpoint_service,
                    "p95_latency_ms": p95[1] * 1000,
                    "sample_count": count[1],
                    "window_start": p95[0] - self.window,
                    "window_end": p95[0],
                    "source": "prometheus_endpoint_histogram",
                    "metric": metric,
                    "selector": selector,
                }
                break
        if endpoint_measurement is None and self.raw_endpoint_provider is not None:
            endpoint_measurement = self.raw_endpoint_provider()
        throttling, pressure, matrix = await asyncio.gather(
            query(
                f'sum by (pod) (rate(container_cpu_cfs_throttled_periods_total{{namespace={ns},container!="",container!="POD"}}[{window}])) / sum by (pod) (rate(container_cpu_cfs_periods_total{{namespace={ns},container!="",container!="POD"}}[{window}]))'
            ),
            query(
                f'max by (pod) (rate(container_pressure_memory_stalled_seconds_total{{namespace={ns},container!="",container!="POD"}}[{window}]))'
            ),
            query('probe_duration_seconds{job="network-prober"} * 1000'),
        )

        def per_pod(rows):
            return {
                r.get("metric", {}).get("pod"): parsed[1]
                for r in rows
                if (parsed := scalar([r])) is not None
            }

        throttle_by_pod, pressure_by_pod = per_pod(throttling), per_pod(pressure)
        identities = defaultdict(list)
        for pod in result.pop("pod_identity"):
            identities[pod["service"]].append(pod["pod"])
        for service in result["services"]:
            names = identities[service["name"]]
            ratios = [throttle_by_pod.get(name) for name in names]
            service["cpu_throttled_ratio"] = (
                max(ratios)
                if ratios and all(v is not None and 0 <= v <= 1 for v in ratios)
                else None
            )
            ratios = [pressure_by_pod.get(name) for name in names]
            service["memory_pressure"] = (
                any(v >= 0.1 for v in ratios)
                if ratios and all(v is not None and 0 <= v <= 1 for v in ratios)
                else None
            )
            if service["name"] == self.endpoint_service and endpoint_measurement:
                service["p95_latency_ms"] = endpoint_measurement["p95_latency_ms"]
                service["request_rate_rps"] = (
                    endpoint_measurement["sample_count"] / self.window
                )
        samples = []
        for row in matrix:
            labels, parsed = row.get("metric", {}), scalar([row])
            if labels.get("source") and labels.get("destination") and parsed:
                samples.append(
                    {
                        "source_node": labels["source"],
                        "destination_node": labels["destination"],
                        "probe_duration_ms": parsed[1],
                        "measured_at": parsed[0],
                        "source": "network-prober",
                        "statistic": "single_probe_duration",
                    }
                )
        result.update(
            {
                "observation_id": uuid.uuid4().hex,
                "observed_at": time.time(),
                "endpoint_measurement": endpoint_measurement,
                "sla_threshold_ms": self.sla,
                "p95_latency_ms": endpoint_measurement["p95_latency_ms"]
                if endpoint_measurement
                else None,
                "network_latency_samples": samples,
                "collection_errors": errors,
                "history_complete": False,
            }
        )
        return result
