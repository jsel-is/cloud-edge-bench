"""Map experiment workloads to HTTP traffic targets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from telemetry.schemas.config import WorkloadConfig, get_settings, load_workloads

EXPERIMENT_SERVICE_IDS: dict[str, str] = {
    "online-boutique": "online_boutique",
    "teastore": "teastore",
    "sock-shop": "sock_shop",
    "deathstarbench-social": "deathstarbench_social",
}

LOCAL_DEFAULT_HOSTS: dict[str, str] = {
    "online_boutique": "http://localhost:8880",
    "teastore": "http://localhost:8881",
    "sock_shop": "http://localhost:8882",
    "deathstarbench_social": "http://localhost:8883",
}

ENV_HOST_KEYS: dict[str, str] = {
    "online_boutique": "CEB_TRAFFIC_BOUTIQUE_URL",
    "teastore": "CEB_TRAFFIC_TEASTORE_URL",
    "sock_shop": "CEB_TRAFFIC_SOCKSHOP_URL",
    "deathstarbench_social": "CEB_TRAFFIC_DEATHSTAR_URL",
}


@dataclass(frozen=True)
class TrafficEndpoint:
    path: str
    weight: int


@dataclass
class TrafficTarget:
    key: str
    name: str
    host: str
    endpoints: list[TrafficEndpoint]


def _traffic_mode() -> str:
    return os.environ.get("CEB_TRAFFIC_MODE", "local").strip().lower()


def resolve_host(service_key: str, cluster_host: str) -> str:
    env_key = ENV_HOST_KEYS.get(service_key)
    if env_key and os.environ.get(env_key):
        return os.environ[env_key].rstrip("/")
    if _traffic_mode() == "cluster":
        return cluster_host.rstrip("/")
    return LOCAL_DEFAULT_HOSTS.get(service_key, cluster_host).rstrip("/")


def build_targets(
    experiment_services: list[str],
    config: WorkloadConfig | None = None,
) -> list[TrafficTarget]:
    """Build HTTP targets from experiment service IDs."""
    workload = config or load_workloads()
    catalog = workload.services or {}
    targets: list[TrafficTarget] = []

    for service_id in experiment_services:
        catalog_key = EXPERIMENT_SERVICE_IDS.get(service_id)
        if not catalog_key:
            continue
        raw = catalog.get(catalog_key)
        if not raw:
            continue
        endpoints = [
            TrafficEndpoint(path=str(item.get("path", "/")), weight=int(item.get("weight", 1)))
            for item in raw.get("endpoints", [])
        ]
        if not endpoints:
            endpoints = [TrafficEndpoint(path="/", weight=1)]
        targets.append(
            TrafficTarget(
                key=catalog_key,
                name=service_id,
                host=resolve_host(catalog_key, str(raw.get("host", ""))),
                endpoints=endpoints,
            )
        )

    if not targets and experiment_services:
        settings = get_settings()
        targets.append(
            TrafficTarget(
                key="online_boutique",
                name="online-boutique",
                host=settings.frontend_probe_url.rstrip("/"),
                endpoints=[TrafficEndpoint(path="/", weight=1)],
            )
        )
    return targets


def targets_summary(targets: list[TrafficTarget]) -> list[dict[str, Any]]:
    return [{"service": t.name, "host": t.host, "endpoints": len(t.endpoints)} for t in targets]
