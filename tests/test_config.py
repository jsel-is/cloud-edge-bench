"""Tests for configuration loading."""

from pathlib import Path

from telemetry.schemas.config import (
    load_encoder_config,
    load_experiments,
    load_graph_config,
    load_topology,
    load_workloads,
)

PROJECT_ROOT = Path(__file__).parent.parent


def test_load_topology() -> None:
    topo = load_topology(PROJECT_ROOT / "infra" / "topology" / "topology.yaml")
    assert topo.cluster_name == "cloud-edge-bench"
    assert len(topo.cloud_nodes) == 1
    assert len(topo.edge_nodes) == 5
    assert len(topo.proximity_edges) == 15


def test_load_experiments() -> None:
    exp = load_experiments(PROJECT_ROOT / "experiments")
    assert "normal" in exp.experiments
    assert "disaster" in exp.experiments
    assert exp.experiments["flash_crowd"].workload_profile == "flash_crowd"


def test_load_workloads() -> None:
    wl = load_workloads(PROJECT_ROOT / "traffic" / "profiles" / "workloads.yaml")
    assert "constant" in wl.profiles


def test_load_graph_config() -> None:
    gc = load_graph_config(PROJECT_ROOT / "telemetry" / "schemas" / "telemetry.yaml")
    assert gc.node_feature_dim == 32
    assert gc.max_nodes == 256


def test_load_encoder_config() -> None:
    ec = load_encoder_config(PROJECT_ROOT / "telemetry" / "schemas" / "telemetry.yaml")
    assert ec.embedding_dim == 256
    assert ec.num_heads == 8
