"""Focused tests for the MEMOIR offline scalability ablation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from graph_builder.topology import GraphBuilder
from papers.memoir.dreamer import ACTION_DIM
from papers.memoir.scalability_runner import (
    BenchmarkConfig,
    run_scalability,
    synthetic_dependencies,
    synthetic_telemetry,
    synthetic_topology,
)
from telemetry.schemas.config import GraphConfig


def test_synthetic_topology_and_dependencies_are_deterministic() -> None:
    topology = synthetic_topology(12)
    dependencies = synthetic_dependencies(10, 4)

    assert len(topology.all_nodes) == 12
    assert len(topology.proximity_edges) == 12
    assert len(dependencies) == 40
    assert len(set(dependencies)) == len(dependencies)


def test_graph_size_matches_requested_scale() -> None:
    num_nodes = 12
    num_services = 10
    mean_degree = 2
    dependencies = synthetic_dependencies(num_services, mean_degree)
    telemetry = synthetic_telemetry(
        num_nodes, num_services, dependencies, seed=42
    )
    graph = GraphBuilder(
        topology=synthetic_topology(num_nodes),
        graph_config=GraphConfig(max_nodes=512, max_edges=20000),
        service_dependencies=dependencies,
    ).build_from_telemetry(telemetry)

    assert graph.snapshot.num_nodes == num_nodes + num_services
    assert graph.snapshot.num_edges == (
        num_nodes + num_services + num_services * mean_degree
    )


def test_tiny_scalability_run_exports_finite_metrics(tmp_path) -> None:
    output = run_scalability(
        BenchmarkConfig(
            repeats=2,
            warmups=0,
            seed=7,
            memory_size=32,
            node_counts=(6,),
            service_counts=(10,),
            mean_degrees=(2,),
            target_counts=(1,),
        ),
        out_dir=tmp_path / "scale",
    )
    raw = pd.read_csv(output / "scalability_raw.csv")
    summary = pd.read_csv(output / "scalability_summary.csv")

    assert not raw.empty
    assert not summary.empty
    assert set(raw["action_dim"]) == {ACTION_DIM}
    assert ACTION_DIM == 3
    assert np.isfinite(raw["latency_ms"]).all()
    assert (raw["latency_ms"] >= 0).all()
    assert np.isfinite(summary["latency_ms_p95"]).all()
    assert {
        "telemetry_processing",
        "graph_construction",
        "target_selection",
        "memory_retrieval",
        "latent_imagination",
        "short_horizon_pipeline",
    }.issubset(set(summary["component"]))
