"""CSV serialization helpers for experiment data."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from encoder.model import EncoderOutput
from graph_builder.graph_snapshot import GraphEdge, GraphNode, GraphSnapshot, NodeType


def write_telemetry_csv(path: Path, data: dict[str, Any]) -> None:
    """Flatten telemetry dict into category/key/value rows."""
    timestamp = data.get("timestamp", 0)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "category", "key", "value"])
        for category in (
            "node_metrics",
            "network_metrics",
            "application_metrics",
            "cluster_metrics",
            "vpa_metrics",
        ):
            metrics = data.get(category, {})
            if isinstance(metrics, dict):
                for key, value in metrics.items():
                    writer.writerow([timestamp, category, key, value])
        writer.writerow([timestamp, "meta", "collection_latency_ms", data.get("collection_latency_ms", 0)])


def write_graph_csv(output_dir: Path, snapshot: GraphSnapshot) -> tuple[Path, Path]:
    """Write graph nodes and edges to companion CSV files."""
    ts = int(snapshot.timestamp * 1000)
    nodes_path = output_dir / f"graph_{ts}_nodes.csv"
    edges_path = output_dir / f"graph_{ts}_edges.csv"

    max_node_features = max((len(n.features) for n in snapshot.nodes), default=0)
    max_edge_features = max((len(e.features) for e in snapshot.edges), default=0)

    node_header = ["timestamp", "node_id", "name", "node_type"] + [
        f"feature_{i}" for i in range(max_node_features)
    ]
    with nodes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(node_header)
        for node in snapshot.nodes:
            row = [snapshot.timestamp, node.id, node.name, node.node_type.value, *node.features]
            row.extend([0.0] * (max_node_features - len(node.features)))
            writer.writerow(row)

    edge_header = ["timestamp", "source", "target", "edge_type"] + [
        f"feature_{i}" for i in range(max_edge_features)
    ]
    with edges_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(edge_header)
        for edge in snapshot.edges:
            row = [snapshot.timestamp, edge.source, edge.target, edge.edge_type, *edge.features]
            row.extend([0.0] * (max_edge_features - len(edge.features)))
            writer.writerow(row)

    return nodes_path, edges_path


def write_embedding_csv(path: Path, output: EncoderOutput, timestamp: float | None = None) -> None:
    """Write embedding as a single wide-format CSV row."""
    ts = timestamp or (output.metadata.get("timestamp") if output.metadata else None) or 0
    header = [
        "timestamp",
        "inference_latency_ms",
        "embedding_dim",
        "num_nodes",
    ] + [f"emb_{i}" for i in range(len(output.latent_embedding))]
    row = [
        ts,
        output.inference_latency_ms,
        len(output.latent_embedding),
        output.metadata.get("num_nodes", len(output.node_embeddings)),
        *output.latent_embedding,
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerow(row)


def write_experiment_summary_csv(directory: Path, summary: dict[str, Any]) -> tuple[Path, Path | None]:
    """Write experiment summary metadata and sample time series as CSV."""
    meta_path = directory / "summary.csv"
    meta_fields = [
        "experiment_id",
        "name",
        "description",
        "duration_seconds",
        "samples_collected",
        "network_profile",
        "services",
        "workload_summary",
        "chaos_applied",
    ]
    with meta_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=meta_fields)
        writer.writeheader()
        writer.writerow(
            {
                "experiment_id": summary.get("experiment_id", ""),
                "name": summary.get("name", ""),
                "description": summary.get("description", ""),
                "duration_seconds": summary.get("duration_seconds", 0),
                "samples_collected": summary.get("samples_collected", 0),
                "network_profile": summary.get("network_profile", ""),
                "services": json.dumps(summary.get("services", [])),
                "workload_summary": json.dumps(summary.get("workload_summary", {})),
                "chaos_applied": json.dumps(summary.get("chaos_applied", [])),
            }
        )

    samples_path: Path | None = None
    samples = summary.get("samples", [])
    if samples:
        samples_path = directory / "samples.csv"
        sample_fields = sorted({key for sample in samples for key in sample.keys()})
        with samples_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=sample_fields)
            writer.writeheader()
            writer.writerows(samples)

    return meta_path, samples_path


NODE_UTILIZATION_FIELDS = [
    "timestamp",
    "node_name",
    "tier",
    "cpu_utilization_pct",
    "memory_utilization_pct",
    "network_utilization_pct",
    "pod_count",
]

REPLICA_UTILIZATION_FIELDS = [
    "timestamp",
    "service",
    "namespace",
    "node",
    "running_replicas",
    "total_replicas",
    "cpu_utilization_pct",
    "memory_utilization_pct",
]

LATENCY_FIELDS = ["timestamp", "mean_ms", "p95_ms", "current_ms"]

SERVICE_LATENCY_FIELDS = ["timestamp", "service", "latency_ms", "requests_per_sec"]

SUCCESS_RATE_FIELDS = [
    "timestamp",
    "success_pct",
    "error_rate_pct",
    "request_rate",
    "sla_status",
]


def _append_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def init_experiment_metrics_csv(directory: Path) -> None:
    """Create empty metric CSV files with headers for a new experiment run."""
    directory.mkdir(parents=True, exist_ok=True)
    for path, fields in (
        (directory / "node_utilization.csv", NODE_UTILIZATION_FIELDS),
        (directory / "replica_utilization.csv", REPLICA_UTILIZATION_FIELDS),
        (directory / "latency.csv", LATENCY_FIELDS),
        (directory / "service_latency.csv", SERVICE_LATENCY_FIELDS),
        (directory / "success_rate.csv", SUCCESS_RATE_FIELDS),
    ):
        if path.exists():
            path.unlink()
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()


def append_experiment_metrics_csv(directory: Path, sample: dict[str, Any]) -> None:
    """Append one sample of experiment metrics to CSV files."""
    _append_csv_rows(directory / "node_utilization.csv", NODE_UTILIZATION_FIELDS, sample["node_utilization"])
    _append_csv_rows(
        directory / "replica_utilization.csv", REPLICA_UTILIZATION_FIELDS, sample["replica_utilization"]
    )
    _append_csv_rows(directory / "latency.csv", LATENCY_FIELDS, [sample["latency"]])
    _append_csv_rows(directory / "service_latency.csv", SERVICE_LATENCY_FIELDS, sample["service_latency"])
    _append_csv_rows(directory / "success_rate.csv", SUCCESS_RATE_FIELDS, [sample["success_rate"]])


def load_metric_csv(directory: Path, filename: str) -> list[dict[str, str]]:
    path = directory / filename
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_embeddings_from_csv(directory: Path) -> list[dict[str, Any]]:
    """Load wide-format embedding CSV files."""
    embeddings: list[dict[str, Any]] = []
    for path in sorted(directory.glob("embedding_*.csv")):
        with path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                latent = [float(row[k]) for k in row if k.startswith("emb_")]
                embeddings.append(
                    {
                        "latent_embedding": latent,
                        "embedding_dim": int(row.get("embedding_dim", len(latent))),
                        "inference_latency_ms": float(row.get("inference_latency_ms", 0)),
                        "metadata": {"num_nodes": int(row.get("num_nodes", 0))},
                        "timestamp": float(row.get("timestamp", 0)),
                    }
                )
    return embeddings


def load_graph_snapshots_from_csv(directory: Path) -> list[GraphSnapshot]:
    """Reconstruct graph snapshots from nodes/edges CSV pairs."""
    snapshots: list[GraphSnapshot] = []
    for nodes_path in sorted(directory.glob("graph_*_nodes.csv")):
        ts_token = nodes_path.stem.replace("graph_", "").replace("_nodes", "")
        edges_path = directory / f"graph_{ts_token}_edges.csv"
        if not edges_path.exists():
            continue

        with nodes_path.open("r", encoding="utf-8") as handle:
            node_rows = list(csv.DictReader(handle))
        with edges_path.open("r", encoding="utf-8") as handle:
            edge_rows = list(csv.DictReader(handle))

        if not node_rows:
            continue

        timestamp = float(node_rows[0]["timestamp"])
        nodes: list[GraphNode] = []
        for row in node_rows:
            features = [float(row[k]) for k in row if k.startswith("feature_") and row[k] != ""]
            nodes.append(
                GraphNode(
                    id=row["node_id"],
                    node_type=NodeType(row["node_type"]),
                    name=row["name"],
                    features=features,
                )
            )

        edges: list[GraphEdge] = []
        for row in edge_rows:
            features = [float(row[k]) for k in row if k.startswith("feature_") and row[k] != ""]
            edges.append(
                GraphEdge(
                    source=row["source"],
                    target=row["target"],
                    edge_type=row["edge_type"],
                    features=features,
                )
            )

        snapshots.append(GraphSnapshot(timestamp=timestamp, nodes=nodes, edges=edges))

    return snapshots


def load_experiment_summary_from_csv(directory: Path) -> dict[str, Any] | None:
    """Load experiment summary from CSV files."""
    meta_path = directory / "summary.csv"
    if not meta_path.exists():
        return None

    with meta_path.open("r", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle), None)
    if not row:
        return None

    summary: dict[str, Any] = {
        "experiment_id": row.get("experiment_id", ""),
        "name": row.get("name", ""),
        "description": row.get("description", ""),
        "duration_seconds": float(row.get("duration_seconds", 0)),
        "samples_collected": int(row.get("samples_collected", 0)),
        "network_profile": row.get("network_profile", ""),
        "services": json.loads(row.get("services") or "[]"),
        "workload_summary": json.loads(row.get("workload_summary") or "{}"),
        "chaos_applied": json.loads(row.get("chaos_applied") or "[]"),
        "samples": [],
    }

    samples_path = directory / "samples.csv"
    if samples_path.exists():
        with samples_path.open("r", encoding="utf-8") as handle:
            summary["samples"] = list(csv.DictReader(handle))

    return summary
