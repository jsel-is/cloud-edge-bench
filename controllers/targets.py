"""Resolve scaling targets from cluster workload snapshots."""

from __future__ import annotations

from typing import Any

from controllers.workloads import normalize_workload_ids, services_for_workloads

# Platform / observability workloads — not application scaling targets.
_INFRA_KEYWORDS = (
    "prometheus",
    "grafana",
    "alertmanager",
    "kube-prometheus",
    "chaos-",
    "chaosmesh",
    "metrics-server",
    "state-encoder",
    "locust",
    "controller-manager",
    "coredns",
    "local-path",
    "cert-manager",
    "traefik",
)

# Data stores — typically not horizontally scaled by the RL loop.
_DB_SUFFIXES = (
    "-db",
    "-mongodb",
    "-mysql",
    "-redis",
    "-memcached",
    "-postgres",
)


def is_infra_service(name: str) -> bool:
    """Return True for monitoring/platform/data-layer services."""
    lowered = name.lower()
    if any(keyword in lowered for keyword in _INFRA_KEYWORDS):
        return True
    return any(lowered.endswith(suffix) or lowered == suffix.lstrip("-") for suffix in _DB_SUFFIXES)


def _cluster_service_names(workloads: dict[str, Any]) -> set[str]:
    return {
        str(svc.get("service") or "")
        for svc in workloads.get("services", [])
        if svc.get("service")
    }


def _running_service_names(workloads: dict[str, Any]) -> set[str]:
    return {
        str(svc.get("service") or "")
        for svc in workloads.get("services", [])
        if svc.get("service") and int(svc.get("running_pods", 0) or 0) > 0
    }


def resolve_target_services(
    config: dict[str, Any],
    workloads: dict[str, Any],
    *,
    exclude_infra: bool = True,
) -> list[str]:
    """
    Return services the controller may scale.

    Priority:
    1. ``target_workloads`` — expand benchmark bundles (e.g. ``booking`` → Online Boutique)
    2. ``target_services`` — explicit service/deployment names
    3. empty — whole-cluster scope (running apps in the workload snapshot)
    """
    explicit = [str(s) for s in (config.get("target_services") or []) if s]
    workload_ids = normalize_workload_ids([str(w) for w in (config.get("target_workloads") or []) if w])
    running = _running_service_names(workloads)
    known = _cluster_service_names(workloads)

    if workload_ids:
        candidates = services_for_workloads(workload_ids)
        names = [name for name in candidates if name in running]
        if not names:
            names = [name for name in candidates if name in known]
        if explicit:
            names = sorted(set(names) | set(explicit))
        return sorted(set(names))

    if explicit:
        return sorted(set(explicit))

    names: list[str] = []
    for svc in workloads.get("services", []):
        name = str(svc.get("service") or "")
        if not name:
            continue
        if int(svc.get("running_pods", 0) or 0) <= 0:
            continue
        if exclude_infra and is_infra_service(name):
            continue
        names.append(name)
    return sorted(set(names))


def service_load_summary(
    workloads: dict[str, Any],
    *,
    service_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Per-service utilization rows for agent target selection."""
    allowed = set(service_filter) if service_filter else None
    rows: list[dict[str, Any]] = []
    for svc in workloads.get("services", []):
        name = str(svc.get("service") or "")
        if not name:
            continue
        if allowed is not None and name not in allowed:
            continue
        cpu = float(svc.get("avg_cpu_utilization_pct", 0) or 0)
        mem = float(svc.get("avg_memory_utilization_pct", 0) or 0)
        rows.append(
            {
                "name": name,
                "cpu_pct": round(cpu, 1),
                "memory_pct": round(mem, 1),
                "load_score": round(cpu + mem, 1),
                "running_pods": int(svc.get("running_pods", 0) or 0),
                "pod_count": int(svc.get("pod_count", 0) or 0),
            }
        )
    rows.sort(key=lambda row: row["load_score"], reverse=True)
    return rows


def pick_scaling_target(
    services: list[str],
    observation: dict[str, Any],
    step_index: int,
) -> str:
    """
    Choose which service to scale this step.

    Prefers the highest-load services in the cluster-wide observation metadata.
    """
    if not services:
        return ""

    details = (observation.get("metadata") or {}).get("services") or []
    if isinstance(details, list) and details:
        by_name = {
            str(row["name"]): row
            for row in details
            if isinstance(row, dict) and row.get("name")
        }
        scored = []
        for name in services:
            row = by_name.get(name, {})
            score = float(row.get("load_score", row.get("cpu_pct", 0) + row.get("memory_pct", 0)))
            scored.append((score, name))
        if scored:
            scored.sort(reverse=True)
            hottest = [name for _, name in scored[: max(1, min(3, len(scored)))]]
            return hottest[step_index % len(hottest)]

    return services[step_index % len(services)]
