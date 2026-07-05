"""Resolve nodes and pods each experiment scenario focuses on."""

from __future__ import annotations

from typing import Any

from telemetry.schemas.config import ChaosAction, ExperimentScenario, TopologyConfig
from controllers.workloads import WORKLOAD_BUNDLES, pods_for_workloads

PLACEMENT_SERVICES: dict[str, list[str]] = {
    "edge_services": ["frontend", "cartservice", "recommendationservice", "redis"],
    "cloud_services": ["checkoutservice", "paymentservice", "productcatalogservice"],
}


def _cloud_nodes(topology: TopologyConfig) -> list[str]:
    return [node.name for node in topology.cloud_nodes]


def _edge_nodes(topology: TopologyConfig) -> list[str]:
    return [node.name for node in topology.edge_nodes]


def _all_nodes(topology: TopologyConfig) -> list[str]:
    return _cloud_nodes(topology) + _edge_nodes(topology)


def _resolve_node_target(target: str, topology: TopologyConfig) -> list[str]:
    if target in ("all", ""):
        return _all_nodes(topology)
    if target == "cloud":
        return _cloud_nodes(topology)
    if target == "edge":
        return _edge_nodes(topology)
    return [target]


def _chaos_focus(action: ChaosAction, topology: TopologyConfig) -> tuple[list[str], list[str], str]:
    nodes: list[str] = []
    pods: list[str] = []
    label = f"{action.type} → {action.target}"

    if action.type == "node_failure":
        nodes = _resolve_node_target(action.target, topology)
        label = f"Node failure on {action.target}"
    elif action.type == "pod_failure":
        pods = [action.target]
        label = f"Pod kill: {action.target}"
    elif action.type in {"cpu_stress", "memory_stress"}:
        nodes = _resolve_node_target(action.target, topology)
        label = f"{action.type.replace('_', ' ')} on {action.target}"
    elif action.type == "network_delay":
        nodes = _resolve_node_target(action.target, topology)
        if action.target == "edge":
            pods = list(PLACEMENT_SERVICES["edge_services"])
        elif action.target in ("all", ""):
            pods = list(WORKLOAD_BUNDLES["online-boutique"]["services"])
        label = f"Network delay on {action.target}"
    elif action.type == "disk_stress":
        nodes = _all_nodes(topology)

    return nodes, pods, label


def _workload_pods(services: list[str]) -> list[str]:
    return pods_for_workloads(services)


def _default_nodes(scenario: ExperimentScenario, topology: TopologyConfig) -> list[str]:
    if scenario.network_profile == "edge_to_cloud":
        return _cloud_nodes(topology) + _edge_nodes(topology)
    return _all_nodes(topology)


def describe_experiment_focus(
    scenario: ExperimentScenario,
    topology: TopologyConfig | None = None,
) -> dict[str, Any]:
    """Return nodes, pods, and chaos notes for a scenario."""
    if topology is None:
        from telemetry.schemas.config import load_topology

        topology = load_topology()

    nodes: set[str] = set()
    pods: set[str] = set()
    chaos_targets: list[str] = []

    pods.update(_workload_pods(scenario.services))

    if scenario.chaos:
        for action in scenario.chaos:
            action_nodes, action_pods, label = _chaos_focus(action, topology)
            nodes.update(action_nodes)
            pods.update(action_pods)
            chaos_targets.append(label)
    else:
        nodes.update(_default_nodes(scenario, topology))

    if scenario.network_profile == "disaster":
        nodes.update(_all_nodes(topology))
        chaos_targets.append("Cluster-wide disaster network profile")

    if scenario.network_profile == "degraded":
        nodes.update(_edge_nodes(topology))
        pods.update(PLACEMENT_SERVICES["edge_services"])
        chaos_targets.append("Degraded edge network profile")

    if scenario.network_profile == "edge_to_cloud":
        pods.update(PLACEMENT_SERVICES["edge_services"] + PLACEMENT_SERVICES["cloud_services"])
        chaos_targets.append("Elevated edge↔cloud latency profile")

    return {
        "workloads": list(scenario.services),
        "nodes": sorted(nodes),
        "pods": sorted(pods),
        "chaos_targets": chaos_targets,
        "focus_summary": _format_summary(sorted(nodes), sorted(pods)),
    }


def _format_summary(nodes: list[str], pods: list[str]) -> str:
    node_part = ", ".join(nodes[:4])
    if len(nodes) > 4:
        node_part += f" +{len(nodes) - 4} more"
    pod_part = ", ".join(pods[:5])
    if len(pods) > 5:
        pod_part += f" +{len(pods) - 5} more"
    return f"Nodes: {node_part or '—'} · Pods: {pod_part or '—'}"
