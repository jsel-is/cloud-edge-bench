"""Benchmark workload bundles and service membership for controllers and experiments."""

from __future__ import annotations

from typing import Any

WORKLOAD_BUNDLES: dict[str, dict[str, list[str]]] = {
    "online-boutique": {
        "label": "Online Boutique",
        "entry_pods": ["frontend"],
        "services": [
            "frontend",
            "cartservice",
            "checkoutservice",
            "productcatalogservice",
            "currencyservice",
            "paymentservice",
            "shippingservice",
            "emailservice",
            "recommendationservice",
            "adservice",
            "redis",
        ],
    },
    "teastore": {
        "label": "TeaStore",
        "entry_pods": ["teastore-recommender"],
        "services": [
            "teastore-registry",
            "teastore-auth",
            "teastore-persistence",
            "teastore-recommender",
            "teastore-image",
        ],
    },
    "sock-shop": {
        "label": "Sock Shop",
        "entry_pods": ["front-end"],
        "services": [
            "front-end",
            "catalogue",
            "catalogue-db",
            "carts",
            "orders",
            "orders-db",
            "payment",
            "shipping",
            "user",
            "user-db",
            "queue-master",
            "rabbitmq",
        ],
    },
    "deathstarbench-social": {
        "label": "DeathStarBench Social",
        "entry_pods": ["social-network-nginx"],
        "services": [
            "social-network-nginx",
            "social-graph-service",
            "home-timeline-service",
            "user-timeline-service",
            "post-storage-service",
            "user-service",
            "media-service",
            "text-service",
            "url-shorten-service",
        ],
    },
    "synthetic-cpu": {
        "label": "Synthetic CPU",
        "entry_pods": ["synthetic-cpu-burn"],
        "services": ["synthetic-cpu-burn"],
    },
    "synthetic-network": {
        "label": "Synthetic Network",
        "entry_pods": ["synthetic-network-gen"],
        "services": ["synthetic-network-gen"],
    },
}

# Friendly aliases for controller / experiment config.
WORKLOAD_ALIASES: dict[str, str] = {
    "boutique": "online-boutique",
    "booking": "online-boutique",
    "online_boutique": "online-boutique",
    "sockshop": "sock-shop",
    "sock_shop": "sock-shop",
    "deathstarbench": "deathstarbench-social",
    "deathstar": "deathstarbench-social",
}


def normalize_workload_id(workload_id: str) -> str | None:
    """Map alias or canonical workload id; None if unknown."""
    key = workload_id.strip().lower()
    if not key:
        return None
    if key in WORKLOAD_BUNDLES:
        return key
    return WORKLOAD_ALIASES.get(key)


def normalize_workload_ids(workload_ids: list[str] | None) -> list[str]:
    """Return deduplicated canonical workload ids."""
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in workload_ids or []:
        canonical = normalize_workload_id(str(raw))
        if canonical and canonical not in seen:
            seen.add(canonical)
            resolved.append(canonical)
    return resolved


def services_for_workloads(workload_ids: list[str]) -> list[str]:
    """All deployment/service names declared for the given workload bundles."""
    names: list[str] = []
    seen: set[str] = set()
    for workload_id in normalize_workload_ids(workload_ids):
        bundle = WORKLOAD_BUNDLES.get(workload_id, {})
        for name in bundle.get("services", []):
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def pods_for_workloads(workload_ids: list[str]) -> list[str]:
    """Entry pods and service names associated with workload bundles."""
    pods: set[str] = set()
    for workload_id in normalize_workload_ids(workload_ids):
        bundle = WORKLOAD_BUNDLES.get(workload_id, {})
        pods.update(bundle.get("entry_pods", []))
        pods.update(bundle.get("services", []))
    return sorted(pods)


def list_workload_catalog() -> list[dict[str, Any]]:
    """Catalog entries for API / GUI."""
    rows: list[dict[str, Any]] = []
    for workload_id, bundle in WORKLOAD_BUNDLES.items():
        rows.append(
            {
                "id": workload_id,
                "label": bundle.get("label", workload_id),
                "entry_pods": bundle.get("entry_pods", []),
                "services": bundle.get("services", []),
                "aliases": sorted(alias for alias, target in WORKLOAD_ALIASES.items() if target == workload_id),
            }
        )
    rows.sort(key=lambda row: row["id"])
    return rows
