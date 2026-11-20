"""Read only measured fields; graph feature vectors and legacy capacities are excluded.

The optional metadata.mop contract uses per-replica service allocations, explicit
physical node units, and caller->callee edges. The legacy observation is untouched.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from .schema import (
    PLANNERS,
    BottleneckHypothesis,
    DreamerDecision,
    Evidence,
    InterventionState,
    NetworkLatencySample,
    NodeState,
    RecentIntervention,
    ServiceState,
    number,
)


def _integer(value: Any) -> int | None:
    parsed = number(value)
    return int(parsed) if parsed is not None and parsed.is_integer() else None


def parse_services(
    rows: list[dict], bounds: dict | None = None
) -> dict[str, ServiceState]:
    bounds = bounds or {}
    result = {}
    numeric = {f.name for f in fields(ServiceState)} - {
        "name",
        "memory_pressure",
        "eligible_nodes",
        "placement_counts",
        "replicas",
        "min_replicas",
        "max_replicas",
    }
    for row in rows:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        name = str(row["name"])
        values = {key: number(row.get(key)) for key in numeric}
        for key in ("cpu_utilization_pct", "memory_utilization_pct"):
            if values[key] is not None and values[key] > 100:
                values[key] = None
        if (
            values["cpu_throttled_ratio"] is not None
            and values["cpu_throttled_ratio"] > 1
        ):
            values["cpu_throttled_ratio"] = None
        placements = {
            str(node): count
            for node, raw in (row.get("placement_counts") or {}).items()
            if (count := _integer(raw)) is not None and count > 0
        }
        result[name] = ServiceState(
            name=name,
            replicas=_integer(row.get("replicas")),
            **values,
            min_replicas=_integer(row.get("min_replicas", bounds.get("min_replicas"))),
            max_replicas=_integer(row.get("max_replicas", bounds.get("max_replicas"))),
            memory_pressure=row.get("memory_pressure")
            if isinstance(row.get("memory_pressure"), bool)
            else None,
            eligible_nodes=tuple(str(n) for n in row.get("eligible_nodes", [])),
            placement_counts=placements,
        )
    return result


def validate_hypotheses(
    raw: list[dict], services: dict[str, ServiceState]
) -> tuple[BottleneckHypothesis, ...]:
    """LLM claims only survive when every supplied observation matches real telemetry."""
    valid = []
    for item in raw:
        try:
            affected = str(item["affected_service"])
            if (
                affected not in services
                or not item["suspected_bottleneck"]
                or not item["explanation"]
            ):
                continue
            evidence = []
            for entry in item["supporting_telemetry_evidence"]:
                svc = services.get(entry["service"])
                metric = str(entry["metric"])
                actual = getattr(svc, metric, None)
                claimed = entry["value"]
                if isinstance(actual, bool):
                    matches = isinstance(claimed, bool) and actual == claimed
                else:
                    a, b = number(actual), number(claimed)
                    matches = (
                        a is not None
                        and b is not None
                        and abs(a - b) <= 1e-6 * max(1.0, a)
                    )
                if not matches:
                    break
                evidence.append(Evidence(entry["service"], metric, claimed))
            else:
                planners = tuple(dict.fromkeys(item["recommended_planners"]))
                if (
                    evidence
                    and any(e.service == affected for e in evidence)
                    and planners
                    and all(p in PLANNERS for p in planners)
                ):
                    valid.append(
                        BottleneckHypothesis(
                            str(item["suspected_bottleneck"]),
                            affected,
                            tuple(evidence),
                            planners,
                            str(item["explanation"]),
                        )
                    )
        except (KeyError, TypeError, AttributeError, ValueError):
            continue
    return tuple(valid)


def build_state(
    observation: dict[str, Any],
    action_space: dict[str, Any],
    *,
    timestamp: float,
    experiment_id: str,
    dreamer: DreamerDecision,
    hypotheses: list[dict] | None = None,
) -> InterventionState:
    metadata = observation.get("metadata") or {}
    payload = metadata.get("mop") or {}
    from .outcomes import measured_endpoint

    endpoint_measurement = measured_endpoint(payload)
    # Legacy fields contain percentages, not physical requests or node capacity.
    legacy = {
        row["name"]: row
        for row in metadata.get("services", [])
        if isinstance(row, dict) and row.get("name")
    }
    explicit = {
        row["name"]: row
        for row in payload.get("services", [])
        if isinstance(row, dict) and row.get("name")
    }
    rows = []
    for name in sorted(legacy.keys() | explicit.keys() | {dreamer.service}):
        old = legacy.get(name, {})
        row = {
            "name": name,
            "replicas": old.get("running_pods"),
            "cpu_utilization_pct": old.get("cpu_pct"),
            "memory_utilization_pct": old.get("memory_pct"),
        }
        row.update(explicit.get(name, {}))
        rows.append(row)
    services = parse_services(rows, action_space)
    nodes = {}
    for row in payload.get("nodes", []):
        if row.get("name"):
            values = {
                f.name: number(row.get(f.name))
                for f in fields(NodeState)
                if f.name != "name"
            }
            # Contradictory headroom is not established capacity.
            for resource, unit in (("cpu", "millicores"), ("memory", "mib")):
                cap = values[f"allocatable_{resource}_{unit}"]
                head = values[f"{resource}_headroom_{unit}"]
                if cap is None or (head is not None and head > cap):
                    values[f"{resource}_headroom_{unit}"] = None
                usage_head = values[f"{resource}_usage_headroom_{unit}"]
                if cap is None or (usage_head is not None and usage_head > cap):
                    values[f"{resource}_usage_headroom_{unit}"] = None
            nodes[str(row["name"])] = NodeState(str(row["name"]), **values)
    deps = []
    for edge in payload.get("dependencies", []):
        if (
            isinstance(edge, (list, tuple))
            and len(edge) == 2
            and all(n in services for n in edge)
        ):
            deps.append(tuple(edge))
    # Reuse structural service_call edges only. Their synthetic latency is ignored.
    graph = observation.get("graph") or {}
    for edge in graph.get("edges", []):
        if edge.get("edge_type") == "service_call":
            pair = tuple(
                str(edge.get(k, "")).removeprefix("service:")
                for k in ("source", "target")
            )
            if all(n in services for n in pair):
                deps.append(pair)
    recent = []
    for row in payload.get("recent_interventions", []):
        ts = number(row.get("timestamp"))
        if ts is not None and ts <= timestamp and isinstance(row.get("executed"), bool):
            recent.append(
                RecentIntervention(
                    str(row.get("service", "")),
                    str(row.get("kind", "")),
                    ts,
                    row["executed"],
                )
            )
    sla = metadata.get("sla") or {}
    p95 = number(payload.get("p95_latency_ms", sla.get("p95_latency_ms")))
    threshold = number(
        payload.get("sla_threshold_ms", sla.get("latency_threshold_ms")), minimum=1e-9
    )
    network_samples = []
    for row in payload.get("network_latency_samples", []):
        if not isinstance(row, dict):
            continue
        duration = number(row.get("probe_duration_ms"))
        measured_at = number(row.get("measured_at"))
        if (
            not row.get("source_node")
            or not row.get("destination_node")
            or duration is None
            or row.get("source") != "network-prober"
            or row.get("statistic") != "single_probe_duration"
            or (measured_at is not None and measured_at > timestamp)
        ):
            continue
        network_samples.append(
            NetworkLatencySample(
                str(row["source_node"]),
                str(row["destination_node"]),
                duration,
                measured_at,
            )
        )
    missing = [
        f"services.{name}.{f.name}"
        for name, svc in services.items()
        for f in fields(ServiceState)
        if getattr(svc, f.name) is None
    ]
    for name, svc in services.items():
        if not svc.placement_counts:
            missing.append(f"services.{name}.placement_counts")
        if not svc.eligible_nodes:
            missing.append(f"services.{name}.eligible_nodes")
    missing += [
        f"nodes.{name}.{f.name}"
        for name, node in nodes.items()
        for f in fields(NodeState)
        if getattr(node, f.name) is None
    ]
    if not nodes:
        missing.append("physical_node_capacity_and_headroom")
    if not deps:
        missing.append("service_dependencies")
    if p95 is None:
        missing.append("p95_latency_ms")
    if threshold is None:
        missing.append("sla_threshold_ms")
    if "recent_interventions" not in payload:
        missing.append("recent_interventions")
    if not network_samples:
        missing.append("network_latency_samples")
    return InterventionState(
        timestamp=timestamp,
        experiment_id=experiment_id,
        target_service=dreamer.service,
        services=services,
        nodes=nodes,
        dependencies=tuple(sorted(set(deps))),
        p95_latency_ms=p95,
        sla_threshold_ms=threshold,
        recent_interventions=tuple(recent),
        hypotheses=validate_hypotheses(hypotheses or [], services),
        missing_telemetry=tuple(missing),
        dreamer=dreamer,
        network_latency_samples=tuple(network_samples),
        observation_id=payload.get("observation_id"),
        observed_at=number(payload.get("observed_at")),
        endpoint_measurement=endpoint_measurement or {},
    )


def manager_metadata(
    services: list[dict],
    telemetry: dict,
    graph: dict,
    *,
    sla_threshold_ms: Any = None,
    workload_source: str | None = None,
    metrics_source: str | None = None,
    latency_measurement: dict | None = None,
) -> dict:
    """Additive forwarding only. Never reinterpret collector zeros or graph vectors.

    Existing collectors aggregate/normalize several fields and default missing
    allocations to zero. Only an explicit unit-bearing mop measurement is trusted
    for physical resources. service_call topology is safe to forward separately.
    """
    payload = dict(telemetry.get("mop") or {})
    # Never reconstruct from graph defaults or the legacy derived RTT values.
    payload.setdefault(
        "network_latency_samples", telemetry.get("network_probe_measurements") or []
    )
    rows = []
    app = telemetry.get("application_metrics") or {}
    for r in services:
        live = workload_source == "kubernetes"
        measured = live and metrics_source in {
            "prometheus",
            "metrics-server",
            "metrics-server+prometheus",
        }
        row = {
            "name": r["name"],
            "replicas": r.get("running_pods") if live else None,
            "cpu_utilization_pct": r.get("cpu_pct") if measured else None,
            "memory_utilization_pct": r.get("memory_pct") if measured else None,
        }
        # Configured Prometheus units are seconds and requests/second. Never
        # substitute P99/P50 or use the collector's unlabelled fallback zeros.
        p95 = number(app.get(f"{r['name']}:latency_p95"))
        if p95 is not None:
            row["p95_latency_ms"] = p95 * 1000.0
        rate = number(app.get(f"{r['name']}:request_rate"))
        if rate is not None:
            row["request_rate_rps"] = rate
        rows.append(row)
    payload.setdefault("services", rows)
    # Legacy SLA summaries can substitute P50 or aggregate multiple services.
    # Only identified request samples establish end-to-end P95 here; callers
    # may supply an explicit end-to-end measurement in telemetry.mop instead.
    latency_measurement = latency_measurement or {}
    end_to_end_p95 = None
    if (
        latency_measurement.get("source") == "traffic_generator"
        and latency_measurement.get("available") is True
    ):
        end_to_end_p95 = number(latency_measurement.get("p95_ms"))
    payload.setdefault("p95_latency_ms", end_to_end_p95)
    payload.setdefault(
        "dependencies",
        [
            [
                str(e["source"]).removeprefix("service:"),
                str(e["target"]).removeprefix("service:"),
            ]
            for e in graph.get("edges", [])
            if e.get("edge_type") == "service_call"
        ],
    )
    if sla_threshold_ms is not None:
        payload.setdefault("sla_threshold_ms", sla_threshold_ms)
    return payload
