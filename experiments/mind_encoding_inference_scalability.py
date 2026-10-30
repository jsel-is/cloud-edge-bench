#!/usr/bin/env python3
"""MIND latency-encoding and scheduling-inference overhead.

Builds a complete pairwise latency matrix of size |V|^2, encodes the
latency-annotated graph with the production Graph Transformer, then runs one
frozen MIND Dueling DDQN action. This is a local CPU computational table, not
a QoS or physical-cluster result.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from encoder.inference import StateEncoderService
from experiments.mind_controller_scalability import (
    DEFAULT_CHECKPOINT,
    checkpoint_sha256,
)
from external_agents.dqn.model import DuelingDDQNAgent
from graph_builder.topology import GraphBuilder
from telemetry.schemas.config import (
    GraphConfig,
    NodeNetwork,
    ProximityEdge,
    TopologyConfig,
    TopologyNode,
)

DEFAULT_NODE_COUNTS = (5, 10, 50, 100)


def latency_matrix_entries(num_nodes: int) -> int:
    return num_nodes * num_nodes


def complete_latency_topology(num_nodes: int) -> TopologyConfig:
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least 2")
    nodes = [
        TopologyNode(
            name=f"node-{index}",
            role="cloud" if index == 0 else "edge",
            network=NodeNetwork(base_latency_ms=2.0 + index % 8),
        )
        for index in range(num_nodes)
    ]
    edges = [
        ProximityEdge(
            source=nodes[source].name,
            target=nodes[target].name,
            weight=0.8,
        )
        for source in range(num_nodes)
        for target in range(num_nodes)
        if source != target
    ]
    return TopologyConfig(
        cluster_name=f"mind-latency-{num_nodes}",
        cloud_nodes=[nodes[0]],
        edge_nodes=nodes[1:],
        proximity_edges=edges,
    )


def complete_latency_telemetry(num_nodes: int, *, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    node_metrics: dict[str, float] = {}
    network_metrics: dict[str, float] = {}
    for source in range(num_nodes):
        name = f"node-{source}"
        node_metrics[f"{name}:cpu_utilization"] = float(rng.uniform(20, 90))
        node_metrics[f"{name}:memory_utilization"] = float(rng.uniform(20, 85))
        node_metrics[f"{name}:pod_count"] = float(4 + source % 12)
        for target in range(num_nodes):
            latency = 0.0 if source == target else float(rng.uniform(1.0, 20.0))
            network_metrics[f"{name}->node-{target}:latency_ms"] = latency
    return {
        "node_metrics": node_metrics,
        "network_metrics": network_metrics,
        "application_metrics": {
            "service-0:request_rate": 80.0,
            "service-0:latency_p50": 12.0,
            "service-0:latency_p99": 40.0,
            "service-0:error_rate": 0.01,
        },
        "cluster_metrics": {
            "service-0:deployment_replicas": 2.0,
            "service-0:replicas_available": 2.0,
            "service-0:node:node-0": 1.0,
        },
        "vpa_metrics": {"service-0:vpa_cpu_recommendation": 0.5},
    }


def _measure(function, *, repeats: int, warmups: int) -> tuple[list[float], Any]:
    result: Any = None
    for _ in range(warmups):
        result = function()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples, result


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for nodes, frame in raw.groupby("nodes", sort=True):
        encoding = frame["encoding_ms"].to_numpy(dtype=float)
        inference = frame["inference_ms"].to_numpy(dtype=float)
        records.append(
            {
                "nodes": int(nodes),
                "latency_matrix_size": int(frame["latency_matrix_size"].iloc[0]),
                "samples": len(frame),
                "graph_nodes": int(frame["graph_nodes"].iloc[0]),
                "graph_edges": int(frame["graph_edges"].iloc[0]),
                "encoding_ms_mean": float(encoding.mean()),
                "encoding_ms_p95": float(np.quantile(encoding, 0.95)),
                "inference_ms_mean": float(inference.mean()),
                "inference_ms_p95": float(np.quantile(inference, 0.95)),
                "graph_ms_mean": float(frame["graph_ms"].mean()),
                "encoder_ms_mean": float(frame["encoder_ms"].mean()),
            }
        )
    return pd.DataFrame(records)


def write_paper_table(out_dir: Path, summary: pd.DataFrame) -> None:
    lines = [
        "TABLE",
        "SCALABILITY ANALYSIS OF MIND LATENCY ENCODING AND SCHEDULING",
        "INFERENCE OVERHEAD",
        "Nodes  Latency Matrix (|V|^2)  Encoding (ms)  Inference Latency (ms)",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"{int(row.nodes):<5}  "
            f"{int(row.latency_matrix_size):<22}  "
            f"{row.encoding_ms_mean:<13.4f}  "
            f"{row.inference_ms_mean:.4f}"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "paper_table.txt").write_text(text, encoding="utf-8")
    markdown = [
        "TABLE",
        "SCALABILITY ANALYSIS OF MIND LATENCY ENCODING AND SCHEDULING",
        "INFERENCE OVERHEAD",
        "",
        "| Nodes | Latency Matrix (|V|^2) | Encoding (ms) | Inference Latency (ms) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        markdown.append(
            f"| {int(row.nodes)} | {int(row.latency_matrix_size)} | "
            f"{row.encoding_ms_mean:.4f} | {row.inference_ms_mean:.4f} |"
        )
    (out_dir / "paper_table.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(text, end="")


def write_figure(out_dir: Path, summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    frame = summary.sort_values("nodes")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)
    axes[0].plot(
        frame["nodes"],
        frame["encoding_ms_mean"],
        marker="o",
        color="#4C78A8",
        label="Encoding",
    )
    axes[0].set_xlabel("Nodes (|V|)")
    axes[0].set_ylabel("Encoding (ms)")
    axes[1].plot(
        frame["nodes"],
        frame["inference_ms_mean"],
        marker="s",
        color="#E45756",
        label="MIND inference",
    )
    axes[1].set_xlabel("Nodes (|V|)")
    axes[1].set_ylabel("Inference latency (ms)")
    for axis in axes:
        axis.grid(alpha=0.3, linewidth=0.5)
    fig.savefig(out_dir / "mind_encoding_inference.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "mind_encoding_inference.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(
    *,
    node_counts: tuple[int, ...] = DEFAULT_NODE_COUNTS,
    repeats: int = 50,
    warmups: int = 10,
    seed: int = 42,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    out_dir: Path,
    require_checkpoint: bool = True,
) -> Path:
    torch.set_num_threads(1)
    encoder = StateEncoderService(device="cpu")
    agent = DuelingDDQNAgent(observation_dim=256, action_dim=3, device="cpu")
    checkpoint_loaded = False
    if checkpoint.exists():
        agent.load(str(checkpoint))
        checkpoint_loaded = True
    elif require_checkpoint:
        raise FileNotFoundError(f"Frozen MIND checkpoint not found: {checkpoint}")
    agent.epsilon = 0.0
    agent.policy_net.eval()

    graph_config = GraphConfig(max_nodes=512, max_edges=20000)
    rows: list[dict[str, Any]] = []
    for num_nodes in node_counts:
        topology = complete_latency_topology(num_nodes)
        telemetry = complete_latency_telemetry(num_nodes, seed=seed + num_nodes)
        builder = GraphBuilder(topology=topology, graph_config=graph_config)
        if len(topology.proximity_edges) != num_nodes * (num_nodes - 1):
            raise RuntimeError("complete latency topology is missing pairwise edges")
        if len(telemetry["network_metrics"]) != latency_matrix_entries(num_nodes):
            raise RuntimeError("latency matrix is not |V|^2")

        warmup_graph = builder.build_from_telemetry(telemetry)

        def build_graph():
            return builder.build_from_telemetry(telemetry)

        def encode_snapshot():
            return encoder.encode(warmup_graph.snapshot)

        graph_samples, graph = _measure(
            build_graph, repeats=repeats, warmups=warmups
        )
        encoder_samples, encoded = _measure(
            encode_snapshot, repeats=repeats, warmups=warmups
        )
        embedding = np.asarray(encoded.latent_embedding, dtype=np.float32)
        if embedding.shape != (agent.obs_dim,):
            raise RuntimeError(
                f"encoder embedding {embedding.shape} != MIND obs_dim {agent.obs_dim}"
            )

        def infer():
            return agent.act(embedding)

        inference_samples, _ = _measure(infer, repeats=repeats, warmups=warmups)
        matrix_size = latency_matrix_entries(num_nodes)
        for repeat, (graph_ms, encoder_ms, inference_ms) in enumerate(
            zip(graph_samples, encoder_samples, inference_samples, strict=True)
        ):
            rows.append(
                {
                    "nodes": num_nodes,
                    "latency_matrix_size": matrix_size,
                    "repeat": repeat,
                    "graph_ms": graph_ms,
                    "encoder_ms": encoder_ms,
                    "encoding_ms": graph_ms + encoder_ms,
                    "inference_ms": inference_ms,
                    "graph_nodes": graph.snapshot.num_nodes,
                    "graph_edges": graph.snapshot.num_edges,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    raw.to_csv(out_dir / "mind_encoding_inference_raw.csv", index=False)
    summary.to_csv(out_dir / "mind_encoding_inference_summary.csv", index=False)
    write_figure(out_dir, summary)
    write_paper_table(out_dir, summary)
    metadata = {
        "study": "MIND latency-encoding and scheduling-inference overhead",
        "node_counts": list(node_counts),
        "repeats": repeats,
        "warmups": warmups,
        "seed": seed,
        "checkpoint_loaded": checkpoint_loaded,
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "embedding_dim": 256,
        "encoder": "graph_transformer",
        "inference": "frozen_dueling_ddqn",
        "greedy_evaluation": True,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "limitations": [
            "CPU-only local benchmark with a synthetic complete latency matrix.",
            "Encoding is graph construction plus Graph Transformer encode.",
            "Inference is one greedy MIND action on the 256-d embedding.",
            "No Kubernetes, traffic, or QoS measurement.",
        ],
    }
    (out_dir / "mind_encoding_inference_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def _parse_counts(value: str) -> tuple[int, ...]:
    parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not parsed or any(item < 2 for item in parsed):
        raise argparse.ArgumentTypeError(
            "nodes must be comma-separated integers >= 2"
        )
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark MIND latency encoding and scheduling inference"
    )
    parser.add_argument("--nodes", type=_parse_counts, default=DEFAULT_NODE_COUNTS)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("storage/logs/suites/mind_encoding_inference"),
    )
    parser.add_argument("--allow-random-weights", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        node_counts=tuple(args.nodes),
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        checkpoint=args.checkpoint,
        out_dir=args.out,
        require_checkpoint=not args.allow_random_weights,
    )


if __name__ == "__main__":
    main()
