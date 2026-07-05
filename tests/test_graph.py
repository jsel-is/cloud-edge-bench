"""Tests for graph construction."""

import time

from graph_builder.topology import GraphBuilder
from graph_builder.graph_snapshot import NodeType


def test_build_graph_from_telemetry() -> None:
    builder = GraphBuilder()
    telemetry = {
        "node_metrics": {
            "cloud-1:cpu_utilization": 45.0,
            "edge-1:cpu_utilization": 80.0,
            "edge-1:memory_utilization": 60.0,
        },
        "network_metrics": {},
        "application_metrics": {
            "frontend:request_rate": 100.0,
            "frontend:latency_p99": 0.5,
        },
        "cluster_metrics": {
            "frontend:deployment_replicas": 2.0,
        },
        "vpa_metrics": {},
    }
    graph = builder.build_from_telemetry(telemetry, timestamp=time.time())
    assert graph.snapshot.num_nodes > 0
    assert graph.snapshot.num_edges > 0

    node_types = {n.node_type for n in graph.snapshot.nodes}
    assert NodeType.CLOUD in node_types
    assert NodeType.EDGE in node_types


def test_graph_snapshot_serialization() -> None:
    builder = GraphBuilder()
    telemetry = {"node_metrics": {}, "network_metrics": {}, "application_metrics": {}, "cluster_metrics": {}, "vpa_metrics": {}}
    graph = builder.build_from_telemetry(telemetry)
    data = graph.to_dict()
    assert "nodes" in data
    assert "edges" in data
    assert "timestamp" in data
