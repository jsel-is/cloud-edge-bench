"""Tests for cluster-wide controller target resolution."""

from __future__ import annotations

from controllers.targets import is_infra_service, pick_scaling_target, resolve_target_services
from controllers.workloads import normalize_workload_id, services_for_workloads


def test_is_infra_service() -> None:
    assert is_infra_service("prometheus-kube-prometheus-prometheus")
    assert is_infra_service("carts-db")
    assert not is_infra_service("frontend")


def test_workload_alias_booking() -> None:
    assert normalize_workload_id("booking") == "online-boutique"
    assert "frontend" in services_for_workloads(["booking"])


def test_resolve_target_services_from_workloads() -> None:
    workloads = {
        "services": [
            {"service": "frontend", "running_pods": 2},
            {"service": "checkoutservice", "running_pods": 1},
            {"service": "teastore-recommender", "running_pods": 1},
            {"service": "prometheus", "running_pods": 1},
        ]
    }
    resolved = resolve_target_services({"target_workloads": ["booking"]}, workloads)
    assert resolved == ["checkoutservice", "frontend"]
    assert "teastore-recommender" not in resolved


def test_resolve_target_services_teastore_bundle() -> None:
    workloads = {
        "services": [
            {"service": "teastore-recommender", "running_pods": 1},
            {"service": "teastore-persistence", "running_pods": 1},
            {"service": "frontend", "running_pods": 1},
        ]
    }
    resolved = resolve_target_services({"target_workloads": ["teastore"]}, workloads)
    assert "teastore-recommender" in resolved
    assert "frontend" not in resolved


def test_resolve_target_services_whole_cluster() -> None:
    workloads = {
        "services": [
            {"service": "frontend", "running_pods": 2},
            {"service": "prometheus", "running_pods": 1},
            {"service": "carts-db", "running_pods": 1},
            {"service": "checkoutservice", "running_pods": 1},
            {"service": "offline", "running_pods": 0},
        ]
    }
    resolved = resolve_target_services({"target_workloads": [], "target_services": []}, workloads)
    assert resolved == ["checkoutservice", "frontend"]


def test_resolve_target_services_explicit_override() -> None:
    workloads = {"services": [{"service": "frontend", "running_pods": 1}]}
    resolved = resolve_target_services({"target_services": ["cartservice"]}, workloads)
    assert resolved == ["cartservice"]


def test_pick_scaling_target_prefers_hottest() -> None:
    observation = {
        "metadata": {
            "services": [
                {"name": "frontend", "load_score": 40.0},
                {"name": "cartservice", "load_score": 90.0},
                {"name": "checkoutservice", "load_score": 20.0},
            ]
        }
    }
    target = pick_scaling_target(
        ["frontend", "cartservice", "checkoutservice"],
        observation,
        step_index=0,
    )
    assert target == "cartservice"
