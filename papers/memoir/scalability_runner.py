#!/usr/bin/env python3
"""Offline computational-scalability ablation for MEMOIR.

This benchmark measures local processing costs with synthetic telemetry. It
does not include network RTT, Kubernetes API latency, or closed-loop QoS on a
physically larger deployment.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np
import pandas as pd
import torch

from controllers.targets import pick_scaling_target
from graph_builder.topology import GraphBuilder
from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import ACTION_DIM, DreamerController
from papers.memoir.memory import OrchestrationMemory
from telemetry.collectors.collector import TelemetryCollector
from telemetry.schemas.config import (
    GraphConfig,
    MetricQuery,
    NodeNetwork,
    ProximityEdge,
    TelemetryConfig,
    TopologyConfig,
    TopologyNode,
)

DEFAULT_NODE_COUNTS = (6, 12, 24, 48, 96)
DEFAULT_SERVICE_COUNTS = (10, 25, 50, 100)
DEFAULT_MEAN_DEGREES = (2, 4, 8)
DEFAULT_TARGET_COUNTS = (1, 5, 10, 25, 50, 100)


@dataclass(frozen=True)
class BenchmarkConfig:
    repeats: int = 50
    warmups: int = 10
    seed: int = 42
    memory_size: int = 4096
    imagination_horizon: int = 3
    node_counts: tuple[int, ...] = DEFAULT_NODE_COUNTS
    service_counts: tuple[int, ...] = DEFAULT_SERVICE_COUNTS
    mean_degrees: tuple[int, ...] = DEFAULT_MEAN_DEGREES
    target_counts: tuple[int, ...] = DEFAULT_TARGET_COUNTS


class SyntheticPrometheus:
    """In-memory Prometheus stand-in with scale-dependent result sets."""

    def __init__(self, num_nodes: int, num_services: int, num_links: int) -> None:
        self.num_nodes = num_nodes
        self.num_services = num_services
        self.num_links = num_links
        self.query_count = 0
        self.series_count = 0

    async def health_check(self) -> bool:
        return True

    async def query(self, query: str) -> list[dict[str, Any]]:
        self.query_count += 1
        lowered = query.lower()
        if "network-prober" in lowered:
            results = [
                {
                    "metric": {
                        "source": f"node-{index % self.num_nodes}",
                        "destination": f"node-{(index + 1) % self.num_nodes}",
                    },
                    "value": [0, str(1.0 + index % 7)],
                }
                for index in range(self.num_links)
            ]
        elif any(
            marker in lowered
            for marker in (
                "http",
                "request",
                "deployment",
                "replica",
                "service",
                "container",
                "vpa",
            )
        ):
            results = [
                {
                    "metric": {"service": f"service-{index}"},
                    "value": [0, str(10.0 + index % 11)],
                }
                for index in range(self.num_services)
            ]
        else:
            results = [
                {
                    "metric": {"node": f"node-{index}"},
                    "value": [0, str(20.0 + index % 13)],
                }
                for index in range(self.num_nodes)
            ]
        self.series_count += len(results)
        return results

    def reset_counters(self) -> None:
        self.query_count = 0
        self.series_count = 0


class SyntheticVPA:
    def __init__(self, num_services: int) -> None:
        self.num_services = num_services

    async def get_recommendations(self) -> list[dict[str, Any]]:
        return [
            {
                "target": f"service-{index}",
                "cpu": 0.5 + 0.01 * (index % 10),
                "memory": 256 * 1024 * 1024,
            }
            for index in range(self.num_services)
        ]


def synthetic_topology(num_nodes: int) -> TopologyConfig:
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
            source=nodes[index].name,
            target=nodes[(index + 1) % num_nodes].name,
            weight=0.8,
        )
        for index in range(num_nodes)
    ]
    return TopologyConfig(
        cluster_name=f"synthetic-{num_nodes}",
        cloud_nodes=[nodes[0]],
        edge_nodes=nodes[1:],
        proximity_edges=edges,
    )


def synthetic_dependencies(
    num_services: int, mean_degree: int
) -> list[tuple[str, str]]:
    services = [f"service-{index}" for index in range(num_services)]
    edges: list[tuple[str, str]] = []
    degree = min(mean_degree, max(0, num_services - 1))
    for source_index, source in enumerate(services):
        for offset in range(1, degree + 1):
            edges.append(
                (source, services[(source_index + offset) % num_services])
            )
    return edges


def synthetic_telemetry(
    num_nodes: int,
    num_services: int,
    dependencies: list[tuple[str, str]],
    *,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    node_metrics: dict[str, float] = {}
    network_metrics: dict[str, float] = {}
    for index in range(num_nodes):
        name = f"node-{index}"
        node_metrics[f"{name}:cpu_utilization"] = float(rng.uniform(20, 90))
        node_metrics[f"{name}:memory_utilization"] = float(rng.uniform(20, 85))
        node_metrics[f"{name}:pod_count"] = float(4 + index % 12)
        destination = f"node-{(index + 1) % num_nodes}"
        network_metrics[f"{name}->{destination}:latency_ms"] = float(
            2 + index % 9
        )

    app_metrics: dict[str, float] = {}
    cluster_metrics: dict[str, float] = {}
    vpa_metrics: dict[str, float] = {}
    for index in range(num_services):
        service = f"service-{index}"
        app_metrics[f"{service}:request_rate"] = float(rng.uniform(10, 500))
        app_metrics[f"{service}:latency_p50"] = float(rng.uniform(5, 80))
        app_metrics[f"{service}:latency_p99"] = float(rng.uniform(50, 400))
        app_metrics[f"{service}:error_rate"] = float(rng.uniform(0, 0.08))
        cluster_metrics[f"{service}:deployment_replicas"] = float(
            1 + index % 5
        )
        cluster_metrics[f"{service}:replicas_available"] = float(
            1 + index % 5
        )
        cluster_metrics[f"{service}:node:node-{index % num_nodes}"] = 1.0
        vpa_metrics[f"{service}:vpa_cpu_recommendation"] = float(
            rng.uniform(0.2, 1.5)
        )

    return {
        "node_metrics": node_metrics,
        "network_metrics": network_metrics,
        "application_metrics": app_metrics,
        "cluster_metrics": cluster_metrics,
        "vpa_metrics": vpa_metrics,
        "dependency_count": len(dependencies),
    }


def synthetic_telemetry_config() -> TelemetryConfig:
    return TelemetryConfig(
        node_metrics=[
            MetricQuery(query="node_cpu_utilization", name="cpu_utilization"),
            MetricQuery(
                query="node_memory_utilization", name="memory_utilization"
            ),
            MetricQuery(query="node_pod_count", name="pod_count"),
        ],
        network_metrics=[
            MetricQuery(query="node_network_receive", name="rx_bandwidth_mbps"),
            MetricQuery(
                query="node_network_transmit", name="tx_bandwidth_mbps"
            ),
        ],
        application_metrics=[
            MetricQuery(query="http_request_rate", name="request_rate"),
            MetricQuery(query="http_latency_p95", name="latency_p95"),
            MetricQuery(query="http_error_rate", name="error_rate"),
        ],
        cluster_metrics=[
            MetricQuery(
                query="kube_deployment_replicas", name="deployment_replicas"
            ),
            MetricQuery(
                query="kube_deployment_available_replicas",
                name="replicas_available",
            ),
        ],
        vpa_metrics=[
            MetricQuery(query="vpa_cpu_target", name="vpa_cpu_recommendation")
        ],
    )


def _measure_sync(
    function: Callable[[], Any], *, repeats: int, warmups: int
) -> tuple[list[float], float, Any]:
    result: Any = None
    for _ in range(warmups):
        result = function()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        samples.append((time.perf_counter() - started) * 1000.0)
    tracemalloc.start()
    result = function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return samples, peak / 1024.0, result


async def _measure_async(
    function: Callable[[], Awaitable[Any]], *, repeats: int, warmups: int
) -> tuple[list[float], float, Any]:
    result: Any = None
    for _ in range(warmups):
        result = await function()
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = await function()
        samples.append((time.perf_counter() - started) * 1000.0)
    tracemalloc.start()
    result = await function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return samples, peak / 1024.0, result


def _rows_for_samples(
    *,
    sweep: str,
    component: str,
    scale_value: int,
    samples: list[float],
    peak_memory_kib: float,
    num_nodes: int,
    num_services: int,
    mean_degree: int,
    target_count: int,
    graph_nodes: int = 0,
    graph_edges: int = 0,
    prometheus_queries: int = 0,
    prometheus_series: int = 0,
    horizon: int = 3,
) -> list[dict[str, Any]]:
    return [
        {
            "sweep": sweep,
            "component": component,
            "scale_value": scale_value,
            "repeat": repeat,
            "latency_ms": latency,
            "peak_memory_kib": peak_memory_kib,
            "num_nodes": num_nodes,
            "num_services": num_services,
            "mean_degree": mean_degree,
            "target_count": target_count,
            "graph_nodes": graph_nodes,
            "graph_edges": graph_edges,
            "prometheus_queries": prometheus_queries,
            "prometheus_series": prometheus_series,
            "action_dim": ACTION_DIM,
            "imagination_horizon": horizon,
        }
        for repeat, latency in enumerate(samples)
    ]


async def _benchmark_collector(
    config: BenchmarkConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    telemetry_config = synthetic_telemetry_config()
    fixed_services = 10
    for num_nodes in config.node_counts:
        prometheus = SyntheticPrometheus(
            num_nodes=num_nodes,
            num_services=fixed_services,
            num_links=num_nodes,
        )
        collector = TelemetryCollector(
            config=telemetry_config,
            prometheus=prometheus,  # type: ignore[arg-type]
            vpa=SyntheticVPA(fixed_services),  # type: ignore[arg-type]
        )

        async def collect() -> dict[str, Any]:
            prometheus.reset_counters()
            result = await collector.collect_all()
            result["_query_count"] = prometheus.query_count
            result["_series_count"] = prometheus.series_count
            return result

        samples, peak, result = await _measure_async(
            collect, repeats=config.repeats, warmups=config.warmups
        )
        rows.extend(
            _rows_for_samples(
                sweep="cluster_nodes",
                component="telemetry_processing",
                scale_value=num_nodes,
                samples=samples,
                peak_memory_kib=peak,
                num_nodes=num_nodes,
                num_services=fixed_services,
                mean_degree=2,
                target_count=fixed_services,
                prometheus_queries=int(result["_query_count"]),
                prometheus_series=int(result["_series_count"]),
                horizon=config.imagination_horizon,
            )
        )
    return rows


def _benchmark_graph(config: BenchmarkConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fixed_nodes = 24
    topology = synthetic_topology(fixed_nodes)
    graph_config = GraphConfig(max_nodes=512, max_edges=20000)
    for num_services in config.service_counts:
        for mean_degree in config.mean_degrees:
            dependencies = synthetic_dependencies(num_services, mean_degree)
            telemetry = synthetic_telemetry(
                fixed_nodes,
                num_services,
                dependencies,
                seed=config.seed + num_services + mean_degree,
            )
            builder = GraphBuilder(
                topology=topology,
                graph_config=graph_config,
                service_dependencies=dependencies,
            )
            samples, peak, graph = _measure_sync(
                lambda: builder.build_from_telemetry(telemetry),
                repeats=config.repeats,
                warmups=config.warmups,
            )
            rows.extend(
                _rows_for_samples(
                    sweep="service_graph",
                    component="graph_construction",
                    scale_value=num_services,
                    samples=samples,
                    peak_memory_kib=peak,
                    num_nodes=fixed_nodes,
                    num_services=num_services,
                    mean_degree=mean_degree,
                    target_count=num_services,
                    graph_nodes=graph.snapshot.num_nodes,
                    graph_edges=graph.snapshot.num_edges,
                    horizon=config.imagination_horizon,
                )
            )
    return rows


def _build_memory(config: BenchmarkConfig) -> OrchestrationMemory:
    memory = OrchestrationMemory(
        MemoirConfig(
            memory_dim=32,
            memory_capacity=config.memory_size,
            min_quality_retain=0.0,
        )
    )
    rng = np.random.default_rng(config.seed)
    for index in range(config.memory_size):
        memory.add(
            rng.normal(size=32).astype(np.float32),
            action=index % ACTION_DIM,
            quality=float(rng.uniform(0.5, 1.0)),
        )
    return memory


def _benchmark_decision(config: BenchmarkConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(config.seed)
    memory = _build_memory(config)
    query = rng.normal(size=32).astype(np.float32)
    controller = DreamerController(
        obs_dim=21,
        config=MemoirConfig(
            device="cpu",
            imagination_horizon=config.imagination_horizon,
        ),
    )
    latent = torch.as_tensor(
        rng.normal(size=(1, controller.config.latent_dim)).astype(np.float32)
    )

    for target_count in config.target_counts:
        services = [f"service-{index}" for index in range(target_count)]
        details = [
            {
                "name": service,
                "cpu_pct": float(rng.uniform(10, 95)),
                "memory_pct": float(rng.uniform(10, 90)),
            }
            for service in services
        ]
        observation = {"metadata": {"services": details}}
        step = target_count % 7

        functions: list[tuple[str, Callable[[], Any]]] = [
            (
                "target_selection",
                lambda: pick_scaling_target(
                    services, observation, step_index=step
                ),
            ),
            ("memory_retrieval", lambda: memory.retrieve(query, top_k=5)),
            (
                "latent_imagination",
                lambda: controller.preferred_action_from_imagination(latent),
            ),
            (
                "short_horizon_pipeline",
                lambda: (
                    pick_scaling_target(services, observation, step_index=step),
                    memory.retrieve(query, top_k=5),
                    controller.preferred_action_from_imagination(latent),
                ),
            ),
        ]
        for component, function in functions:
            samples, peak, _ = _measure_sync(
                function,
                repeats=config.repeats,
                warmups=config.warmups,
            )
            rows.extend(
                _rows_for_samples(
                    sweep="eligible_targets",
                    component=component,
                    scale_value=target_count,
                    samples=samples,
                    peak_memory_kib=peak,
                    num_nodes=24,
                    num_services=target_count,
                    mean_degree=4,
                    target_count=target_count,
                    horizon=config.imagination_horizon,
                )
            )
    return rows


def _bootstrap_ci(
    values: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    if values.size < 2:
        value = float(values.mean())
        return value, value
    indices = rng.integers(
        0, values.size, size=(2000, values.size), endpoint=False
    )
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(raw: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    group_columns = [
        "sweep",
        "component",
        "scale_value",
        "num_nodes",
        "num_services",
        "mean_degree",
        "target_count",
        "action_dim",
        "imagination_horizon",
    ]
    for keys, group in raw.groupby(group_columns, sort=True):
        values = group["latency_ms"].to_numpy(dtype=float)
        ci_low, ci_high = _bootstrap_ci(values, rng)
        row = dict(zip(group_columns, keys))
        row.update(
            {
                "samples": len(values),
                "latency_ms_mean": float(values.mean()),
                "latency_ms_median": float(np.median(values)),
                "latency_ms_p95": float(np.quantile(values, 0.95)),
                "latency_ms_ci95_low": ci_low,
                "latency_ms_ci95_high": ci_high,
                "peak_memory_kib": float(group["peak_memory_kib"].max()),
                "graph_nodes": int(group["graph_nodes"].max()),
                "graph_edges": int(group["graph_edges"].max()),
                "prometheus_queries": int(
                    group["prometheus_queries"].max()
                ),
                "prometheus_series": int(group["prometheus_series"].max()),
            }
        )
        rows.append(row)

    summary = pd.DataFrame(rows)
    slopes: dict[str, float] = {}
    slope_groups = summary.groupby(
        ["sweep", "component", "mean_degree"], sort=True
    )
    for (sweep, component, degree), group in slope_groups:
        group = group.sort_values("scale_value")
        if len(group) < 2:
            continue
        x = group["scale_value"].to_numpy(dtype=float)
        y = np.maximum(
            group["latency_ms_median"].to_numpy(dtype=float), 1e-9
        )
        slope = float(np.polyfit(np.log(x), np.log(y), 1)[0])
        key = f"{sweep}/{component}/degree_{int(degree)}"
        slopes[key] = slope
        mask = (
            (summary["sweep"] == sweep)
            & (summary["component"] == component)
            & (summary["mean_degree"] == degree)
        )
        summary.loc[mask, "empirical_loglog_slope"] = slope
    return summary, slopes


def _environment_metadata() -> dict[str, Any]:
    try:
        import faiss  # type: ignore

        faiss_version = getattr(faiss, "__version__", "available")
    except ImportError:
        faiss_version = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "faiss": faiss_version,
    }


def run_scalability(
    config: BenchmarkConfig,
    *,
    out_dir: Path | None = None,
) -> Path:
    torch.set_num_threads(1)
    np.random.seed(config.seed)
    output = out_dir or Path(
        "storage/logs/agents/memoir"
    ) / f"scalability_offline_{time.strftime('%Y%m%d_%H%M%S')}"
    output.mkdir(parents=True, exist_ok=True)

    started = time.time()
    rows = asyncio.run(_benchmark_collector(config))
    rows.extend(_benchmark_graph(config))
    rows.extend(_benchmark_decision(config))
    raw = pd.DataFrame(rows)
    summary, slopes = summarize(raw, config.seed)
    raw.to_csv(output / "scalability_raw.csv", index=False)
    summary.to_csv(output / "scalability_summary.csv", index=False)
    (output / "scaling_slopes.json").write_text(
        json.dumps(slopes, indent=2)
    )

    metadata = {
        "study": "offline computational scalability",
        "limitations": [
            "Synthetic Prometheus responses exclude network RTT.",
            "No Kubernetes API or replica-application latency is measured.",
            "No closed-loop QoS claim is made for larger physical clusters.",
        ],
        "config": asdict(config),
        "environment": _environment_metadata(),
        "elapsed_seconds": round(time.time() - started, 3),
        "raw_csv": str(output / "scalability_raw.csv"),
        "summary_csv": str(output / "scalability_summary.csv"),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    return output


def _parse_ints(value: str) -> tuple[int, ...]:
    parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the offline MEMOIR computational-scalability ablation"
    )
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-size", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument(
        "--nodes", type=_parse_ints, default=DEFAULT_NODE_COUNTS
    )
    parser.add_argument(
        "--services", type=_parse_ints, default=DEFAULT_SERVICE_COUNTS
    )
    parser.add_argument(
        "--degrees", type=_parse_ints, default=DEFAULT_MEAN_DEGREES
    )
    parser.add_argument(
        "--targets", type=_parse_ints, default=DEFAULT_TARGET_COUNTS
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a minimal matrix with two repeats",
    )
    args = parser.parse_args()

    if args.smoke:
        args.repeats = 2
        args.warmups = 1
        args.nodes = (6, 12)
        args.services = (10, 25)
        args.degrees = (2, 4)
        args.targets = (1, 10)

    config = BenchmarkConfig(
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        memory_size=args.memory_size,
        imagination_horizon=args.horizon,
        node_counts=tuple(args.nodes),
        service_counts=tuple(args.services),
        mean_degrees=tuple(args.degrees),
        target_counts=tuple(args.targets),
    )
    run_scalability(config, out_dir=args.out)


if __name__ == "__main__":
    main()
