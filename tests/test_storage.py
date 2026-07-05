"""Tests for CSV-first storage."""

import time
from pathlib import Path

from encoder.model import EncoderOutput
from graph_builder.graph_snapshot import GraphEdge, GraphNode, GraphSnapshot, NodeType
from storage.manager import StorageManager
from storage.metrics import extract_experiment_sample


def test_experiment_metrics_csv(tmp_path: Path) -> None:
    storage = StorageManager(base_dir=tmp_path)
    storage.begin_experiment_metrics("normal")

    sample = extract_experiment_sample(
        timestamp=1000.0,
        telemetry={
            "application_metrics": {"frontend:latency_p50": 0.05, "frontend:request_rate": 10.0},
            "network_metrics": {"cloud-1->edge-1:latency_ms": 15.0},
            "node_metrics": {},
        },
        workloads={
            "namespace": "cloud-edge-bench",
            "pods": [
                {
                    "service": "frontend",
                    "node": "k3d-cloud-edge-bench-server-0",
                    "node_tier": "cloud",
                    "cpu_utilization_pct": 40.0,
                    "memory_utilization_pct": 35.0,
                }
            ],
            "services": [
                {
                    "service": "frontend",
                    "pod_count": 1,
                    "running_pods": 1,
                    "avg_cpu_utilization_pct": 40.0,
                    "avg_memory_utilization_pct": 35.0,
                }
            ],
        },
        graph_dict={
            "nodes": [
                {
                    "id": "node:cloud-1",
                    "node_type": "cloud",
                    "name": "cloud-1",
                    "features": [0.5, 0.4],
                }
            ],
            "edges": [],
            "metadata": {},
        },
    )
    storage.append_experiment_metrics("normal", sample)

    metrics = storage.load_experiment_metrics("normal")
    assert len(metrics["node_utilization"]) >= 1
    assert len(metrics["replica_utilization"]) == 1
    assert len(metrics["latency"]) == 1
    assert len(metrics["success_rate"]) == 1
    assert float(metrics["latency"][0]["mean_ms"]) > 0


def test_save_and_load_embedding(tmp_path: Path) -> None:
    storage = StorageManager(base_dir=tmp_path)
    output = EncoderOutput(
        latent_embedding=[0.1] * 256,
        inference_latency_ms=3.5,
        metadata={"num_nodes": 4},
    )
    path = storage.save_embedding(output, "emb-exp")
    assert path.suffix == ".csv"
    loaded = storage.load_embeddings("emb-exp")
    assert len(loaded) == 1
    assert len(loaded[0]["latent_embedding"]) == 256


def test_save_and_load_experiment_summary(tmp_path: Path) -> None:
    storage = StorageManager(base_dir=tmp_path)
    storage.begin_experiment_metrics("normal")
    summary = {
        "experiment_id": "normal",
        "name": "Normal Operation",
        "description": "Baseline",
        "duration_seconds": 60,
        "samples_collected": 2,
        "network_profile": "default",
        "services": ["frontend"],
        "workload_summary": {"rps": 10},
        "chaos_applied": [],
        "samples": [
            {"timestamp": 1.0, "mean_latency_ms": 12.0, "success_pct": 99.5},
            {"timestamp": 2.0, "mean_latency_ms": 14.0, "success_pct": 99.1},
        ],
    }
    path = storage.save_experiment_summary("normal", summary)
    assert path.name == "summary.csv"
    loaded = storage.load_experiment_summary("normal")
    assert loaded is not None
    assert loaded["experiment_id"] == "normal"
    assert len(loaded["samples"]) == 2


def test_save_and_load_graph_with_edges(tmp_path: Path) -> None:
    storage = StorageManager(base_dir=tmp_path)
    snapshot = GraphSnapshot(
        timestamp=time.time(),
        nodes=[
            GraphNode(id="n1", node_type=NodeType.CLOUD, name="cloud-1", features=[1.0, 2.0]),
            GraphNode(id="n2", node_type=NodeType.EDGE, name="edge-1", features=[3.0]),
        ],
        edges=[GraphEdge(source="n1", target="n2", edge_type="network", features=[0.5])],
    )
    storage.save_graph(snapshot, "graph-exp")
    loaded = storage.load_graph_snapshots("graph-exp")
    assert len(loaded) == 1
    assert len(loaded[0].nodes) == 2
