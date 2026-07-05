"""Tests for experiment focus resolution."""

from pathlib import Path

from experiments.focus import describe_experiment_focus
from telemetry.schemas.config import load_experiments, load_topology

PROJECT_ROOT = Path(__file__).parent.parent


def test_normal_focuses_on_all_nodes_and_boutique() -> None:
    experiments = load_experiments(PROJECT_ROOT / "experiments")
    topology = load_topology(PROJECT_ROOT / "infra" / "topology" / "topology.yaml")
    focus = describe_experiment_focus(experiments.experiments["normal"], topology)

    assert "cloud-1" in focus["nodes"]
    assert "edge-2" in focus["nodes"]
    assert "frontend" in focus["pods"]
    assert "checkoutservice" in focus["pods"]


def test_node_failure_focuses_on_edge_2() -> None:
    experiments = load_experiments(PROJECT_ROOT / "experiments")
    topology = load_topology(PROJECT_ROOT / "infra" / "topology" / "topology.yaml")
    focus = describe_experiment_focus(experiments.experiments["node_failure"], topology)

    assert focus["nodes"] == ["edge-2"]
    assert any("Node failure" in item for item in focus["chaos_targets"])


def test_disaster_includes_multiple_chaos_targets() -> None:
    experiments = load_experiments(PROJECT_ROOT / "experiments")
    topology = load_topology(PROJECT_ROOT / "infra" / "topology" / "topology.yaml")
    focus = describe_experiment_focus(experiments.experiments["disaster"], topology)

    assert "edge-2" in focus["nodes"]
    assert "checkoutservice" in focus["pods"]
    assert len(focus["chaos_targets"]) >= 4


def test_multi_service_lists_all_workload_pods() -> None:
    experiments = load_experiments(PROJECT_ROOT / "experiments")
    topology = load_topology(PROJECT_ROOT / "infra" / "topology" / "topology.yaml")
    focus = describe_experiment_focus(experiments.experiments["multi_service_congestion"], topology)

    assert "teastore-recommender" in focus["pods"]
    assert "frontend" in focus["pods"]
