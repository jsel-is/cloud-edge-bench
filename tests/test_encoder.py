"""Tests for Graph Transformer encoder."""

import time

from encoder.model import GraphTransformerEncoder
from graph_builder.topology import GraphBuilder
from graph_builder.graph_snapshot import GraphNode, GraphSnapshot, NodeType


def test_encoder_forward() -> None:
    encoder = GraphTransformerEncoder()
    snapshot = GraphSnapshot(
        timestamp=time.time(),
        nodes=[
            GraphNode(id="n1", node_type=NodeType.CLOUD, name="cloud-1", features=[0.5] * 32),
            GraphNode(id="n2", node_type=NodeType.EDGE, name="edge-1", features=[0.3] * 32),
            GraphNode(id="s1", node_type=NodeType.SERVICE, name="frontend", features=[0.7] * 24 + [0.0] * 8),
        ],
        edges=[],
    )
    output = encoder.encode_snapshot(snapshot, device="cpu")
    assert len(output.latent_embedding) == 256
    assert output.inference_latency_ms > 0
    assert len(output.node_embeddings) == 3


def test_encoder_with_attention() -> None:
    encoder = GraphTransformerEncoder()
    builder = GraphBuilder()
    telemetry = {
        "node_metrics": {"cloud-1:cpu_utilization": 50.0},
        "network_metrics": {},
        "application_metrics": {},
        "cluster_metrics": {},
        "vpa_metrics": {},
    }
    graph = builder.build_from_telemetry(telemetry)
    output = encoder.encode_snapshot(graph.snapshot, device="cpu", return_attention=True)
    assert output.attention_weights is not None
    assert len(output.attention_weights) > 0


def test_variable_graph_size() -> None:
    encoder = GraphTransformerEncoder()
    for num_nodes in [2, 5, 10, 20]:
        nodes = [
            GraphNode(
                id=f"n{i}",
                node_type=NodeType.EDGE,
                name=f"edge-{i}",
                features=[float(i) / num_nodes] * 32,
            )
            for i in range(num_nodes)
        ]
        snapshot = GraphSnapshot(timestamp=time.time(), nodes=nodes, edges=[])
        output = encoder.encode_snapshot(snapshot, device="cpu")
        assert len(output.latent_embedding) == 256
