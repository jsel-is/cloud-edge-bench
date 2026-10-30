#!/usr/bin/env python3
"""Offline five-service topology sensitivity: frozen DDQN versus HPA.

The experiment uses topology-coupled synthetic demand. It does not measure
network RTT, Prometheus scrape latency, Kubernetes actuation delay, or a
physical CDN deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from external_agents.dqn.eval_runner import _obs_dim, state_from_observation
from external_agents.dqn.model import DuelingDDQNAgent
from graph_builder.topology import GraphBuilder
from papers.memoir.eval_runner import (
    HPA_CONFIG,
    SimState,
    apply_delta,
    hpa_desired_replicas,
    metrics_from_state,
    observation_from_state,
)
from papers.memoir.scalability_runner import synthetic_topology
from telemetry.schemas.config import GraphConfig

TopologyName = Literal["independent", "chain", "mesh"]
ControllerName = Literal["ddqn", "hpa"]

SERVICES = tuple(f"service-{index}" for index in range(5))
TOPOLOGIES: tuple[TopologyName, ...] = ("independent", "chain", "mesh")
CONTROLLERS: tuple[ControllerName, ...] = ("ddqn", "hpa")
ACTION_NAMES = ("scale_down", "maintain", "scale_up")


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...] = tuple(range(10))
    steps: int = 60
    control_interval_seconds: int = 5
    coupling: float = 0.12
    min_replicas: int = 1
    max_replicas: int = 5
    graph_repeats: int = 100
    graph_warmups: int = 10
    checkpoint: str = (
        "storage/logs/agents/dueling_ddqn/"
        "eval_1000ep_20260915_214444/checkpoint_after_eval.pt"
    )


def topology_edges(name: TopologyName) -> list[tuple[str, str]]:
    if name == "independent":
        return []
    if name == "chain":
        return list(zip(SERVICES[:-1], SERVICES[1:]))
    if name == "mesh":
        return [
            (source, target)
            for source in SERVICES
            for target in SERVICES
            if source != target
        ]
    raise ValueError(f"unknown topology: {name}")


def call_matrix(
    name: TopologyName, coupling: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return adjacency A and visit matrix (I-A)^-1.

    A[i,j] is the expected fraction of requests at service i that generate a
    call to service j. The inverse sums repeated downstream visits.
    """
    adjacency = np.zeros((len(SERVICES), len(SERVICES)), dtype=np.float64)
    index = {service: idx for idx, service in enumerate(SERVICES)}
    for source, target in topology_edges(name):
        adjacency[index[source], index[target]] = coupling
    radius = float(np.max(np.abs(np.linalg.eigvals(adjacency))))
    if radius >= 1.0:
        raise ValueError(
            f"unstable call graph: spectral radius {radius:.3f} >= 1"
        )
    visits = np.linalg.inv(np.eye(len(SERVICES)) - adjacency)
    return adjacency, visits


def generate_bursty_trace(
    seed: int, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate paired external demand and environment noise."""
    rng = np.random.default_rng(seed)
    time_axis = np.arange(steps, dtype=np.float64)
    common = 1.0 + 0.22 * np.sin(2 * np.pi * time_axis / max(steps, 1))
    bursts = (rng.random(steps) < 0.15) * rng.uniform(1.2, 2.1, steps)
    service_weights = np.asarray([1.0, 0.92, 0.84, 0.76, 0.68])
    external = (
        (common + bursts)[:, None] * service_weights[None, :]
        + rng.normal(0.0, 0.06, size=(steps, len(SERVICES)))
    )
    external = np.clip(external, 0.35, None)
    # Two deterministic evaluations per step: before and after scaling.
    noise = rng.random((steps, len(SERVICES), 2, 3))
    return external.astype(np.float64), noise.astype(np.float64)


def propagate_demand(external: np.ndarray, visits: np.ndarray) -> np.ndarray:
    if external.shape[-1] != visits.shape[0]:
        raise ValueError("external demand and visit matrix dimensions differ")
    return external @ visits


def _simulate(
    replicas: int, demand: float, noise: np.ndarray
) -> SimState:
    replicas = max(1, int(replicas))
    load = demand / replicas
    cpu = float(
        np.clip(100.0 * load * (0.85 + 0.1 * noise[0]), 5.0, 100.0)
    )
    memory = float(np.clip(0.65 * cpu + 10.0 * noise[1], 5.0, 100.0))
    pressure = max(0.0, load - 0.9)
    p95 = float(
        np.clip(
            40.0
            + 90.0 * load
            + 450.0 * pressure**2
            + 15.0 * noise[2],
            20.0,
            1200.0,
        )
    )
    success = float(
        np.clip(
            100.0
            - 35.0 * pressure
            - 0.02 * max(0.0, p95 - 200.0),
            70.0,
            100.0,
        )
    )
    return SimState(
        replicas=replicas,
        demand=float(demand),
        cpu_pct=cpu,
        mem_pct=memory,
        p95_ms=p95,
        success_pct=success,
    )


def _service_observation(
    state: SimState, topology: TopologyName, seed: int
) -> dict[str, Any]:
    observation = observation_from_state(state, topology, seed)
    for node in observation["metadata"]["nodes"]:
        node["cpu_capacity"] = 100.0
        node["cpu_used"] = float(node.get("cpu_pct", 0.0))
        node["mem_capacity"] = 100.0
        node["mem_used"] = float(node.get("memory_pct", 0.0))
    return observation


def load_frozen_agent(checkpoint: Path) -> DuelingDDQNAgent:
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    agent = DuelingDDQNAgent(
        observation_dim=_obs_dim(), action_dim=3, device="cpu"
    )
    agent.load(str(checkpoint))
    agent.epsilon = 0.0
    agent.policy_net.eval()
    agent.target_net.eval()
    return agent


def model_fingerprint(agent: DuelingDDQNAgent) -> str:
    digest = hashlib.sha256()
    for parameter in agent.policy_net.parameters():
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _aggregate_step(
    states: list[SimState],
    external: np.ndarray,
    visits: np.ndarray,
) -> dict[str, float]:
    local_latency = np.asarray([state.p95_ms for state in states])
    effective = external @ visits
    external_total = max(float(external.sum()), 1e-9)
    end_to_end = float(
        np.sum(effective * local_latency) / external_total
    )
    weights = effective / max(float(effective.sum()), 1e-9)
    success = float(
        np.sum(weights * np.asarray([state.success_pct for state in states]))
    )
    return {
        "end_to_end_p95_ms": end_to_end,
        "aggregate_success_pct": success,
        "sla_violation": float(end_to_end > 200.0 or success < 95.0),
    }


def _run_track(
    *,
    topology: TopologyName,
    controller_name: ControllerName,
    seed: int,
    external_trace: np.ndarray,
    noise_trace: np.ndarray,
    visits: np.ndarray,
    agent: DuelingDDQNAgent,
    config: StudyConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    replicas = np.full(len(SERVICES), 2, dtype=np.int64)
    service_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    hpa_period = max(
        1,
        int(
            round(
                float(HPA_CONFIG["decision_interval_seconds"])
                / config.control_interval_seconds
            )
        ),
    )

    for step in range(config.steps):
        external = external_trace[step]
        effective = propagate_demand(external[None, :], visits)[0]
        pre_states = [
            _simulate(
                int(replicas[index]),
                float(effective[index]),
                noise_trace[step, index, 0],
            )
            for index in range(len(SERVICES))
        ]

        started = time.perf_counter()
        actions: list[int] = []
        targets: list[int] = []
        for index, state in enumerate(pre_states):
            if controller_name == "ddqn":
                observation = _service_observation(state, topology, seed)
                vector = state_from_observation(observation, agent.obs_dim)
                action = int(agent.act(vector))
                target = apply_delta(
                    int(replicas[index]),
                    action - 1,
                    config.min_replicas,
                    config.max_replicas,
                )
            else:
                if step % hpa_period == 0:
                    target = hpa_desired_replicas(
                        int(replicas[index]),
                        state.cpu_pct,
                        target_cpu=float(HPA_CONFIG["target_cpu_util_pct"]),
                        min_replicas=config.min_replicas,
                        max_replicas=config.max_replicas,
                    )
                else:
                    target = int(replicas[index])
                action = int(np.sign(target - int(replicas[index]))) + 1
            actions.append(action)
            targets.append(target)
        decision_ms = (time.perf_counter() - started) * 1000.0

        previous = replicas.copy()
        replicas = np.asarray(targets, dtype=np.int64)
        post_states = [
            _simulate(
                int(replicas[index]),
                float(effective[index]),
                noise_trace[step, index, 1],
            )
            for index in range(len(SERVICES))
        ]
        aggregate = _aggregate_step(post_states, external, visits)

        efficiencies: list[float] = []
        for index, state in enumerate(post_states):
            metrics = metrics_from_state(state, int(previous[index]))
            efficiencies.append(metrics["efficiency"])
            service_rows.append(
                {
                    "seed": seed,
                    "topology": topology,
                    "controller": controller_name,
                    "step": step,
                    "service": SERVICES[index],
                    "external_demand": float(external[index]),
                    "effective_demand": float(effective[index]),
                    "replicas": int(replicas[index]),
                    "cpu_pct": state.cpu_pct,
                    "memory_pct": state.mem_pct,
                    "local_p95_ms": state.p95_ms,
                    "success_pct": state.success_pct,
                    "efficiency": metrics["efficiency"],
                    "action": ACTION_NAMES[actions[index]],
                    "replica_delta": int(replicas[index] - previous[index]),
                }
            )

        step_rows.append(
            {
                "seed": seed,
                "topology": topology,
                "controller": controller_name,
                "step": step,
                "time_seconds": step * config.control_interval_seconds,
                "end_to_end_p95_ms": aggregate["end_to_end_p95_ms"],
                "aggregate_success_pct": aggregate[
                    "aggregate_success_pct"
                ],
                "sla_violation": aggregate["sla_violation"],
                "total_replicas": int(replicas.sum()),
                "mean_efficiency": float(np.mean(efficiencies)),
                "scaling_actions": int(np.count_nonzero(replicas - previous)),
                "replica_churn": int(np.abs(replicas - previous).sum()),
                "decision_latency_ms": decision_ms,
            }
        )
    return service_rows, step_rows


def _graph_telemetry() -> dict[str, Any]:
    node_metrics: dict[str, float] = {}
    network_metrics: dict[str, float] = {}
    for index in range(6):
        node = f"node-{index}"
        node_metrics[f"{node}:cpu_utilization"] = 45.0 + index
        node_metrics[f"{node}:memory_utilization"] = 50.0 + index
        destination = f"node-{(index + 1) % 6}"
        network_metrics[f"{node}->{destination}:latency_ms"] = 3.0 + index

    app_metrics: dict[str, float] = {}
    cluster_metrics: dict[str, float] = {}
    for index, service in enumerate(SERVICES):
        app_metrics[f"{service}:request_rate"] = 100.0 + 10 * index
        app_metrics[f"{service}:latency_p50"] = 25.0 + index
        app_metrics[f"{service}:latency_p99"] = 120.0 + index
        app_metrics[f"{service}:error_rate"] = 0.01
        cluster_metrics[f"{service}:deployment_replicas"] = 2.0
        cluster_metrics[f"{service}:replicas_available"] = 2.0
        cluster_metrics[f"{service}:node:node-{index % 6}"] = 1.0
    return {
        "node_metrics": node_metrics,
        "network_metrics": network_metrics,
        "application_metrics": app_metrics,
        "cluster_metrics": cluster_metrics,
        "vpa_metrics": {},
    }


def benchmark_graph_processing(
    topology: TopologyName, config: StudyConfig
) -> list[dict[str, Any]]:
    dependencies = topology_edges(topology)
    builder = GraphBuilder(
        topology=synthetic_topology(6),
        graph_config=GraphConfig(max_nodes=64, max_edges=256),
        service_dependencies=dependencies,
    )
    telemetry = _graph_telemetry()
    for _ in range(config.graph_warmups):
        builder.build_from_telemetry(telemetry)
    rows: list[dict[str, Any]] = []
    for repeat in range(config.graph_repeats):
        start = time.perf_counter()
        graph = builder.build_from_telemetry(telemetry)
        latency_ms = (time.perf_counter() - start) * 1000.0
        rows.append(
            {
                "topology": topology,
                "repeat": repeat,
                "state_processing_ms": latency_ms,
                "graph_nodes": graph.snapshot.num_nodes,
                "graph_edges": graph.snapshot.num_edges,
                "service_call_edges": len(dependencies),
            }
        )
    return rows


def _bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    if values.size < 2:
        value = float(values.mean())
        return value, value
    indices = rng.integers(
        0, values.size, size=(5000, values.size), endpoint=False
    )
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(
    steps: pd.DataFrame,
    overhead: pd.DataFrame,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed = (
        steps.groupby(["seed", "topology", "controller"], sort=True)
        .agg(
            mean_end_to_end_p95_ms=("end_to_end_p95_ms", "mean"),
            temporal_p95_end_to_end_ms=(
                "end_to_end_p95_ms",
                lambda values: float(np.quantile(values, 0.95)),
            ),
            sla_violation_rate=("sla_violation", "mean"),
            mean_success_pct=("aggregate_success_pct", "mean"),
            mean_total_replicas=("total_replicas", "mean"),
            mean_efficiency=("mean_efficiency", "mean"),
            scaling_actions=("scaling_actions", "sum"),
            replica_churn=("replica_churn", "sum"),
            mean_decision_latency_ms=("decision_latency_ms", "mean"),
            p95_decision_latency_ms=(
                "decision_latency_ms",
                lambda values: float(np.quantile(values, 0.95)),
            ),
        )
        .reset_index()
    )

    overhead_summary = (
        overhead.groupby("topology", sort=True)
        .agg(
            mean_state_processing_ms=("state_processing_ms", "mean"),
            p95_state_processing_ms=(
                "state_processing_ms",
                lambda values: float(np.quantile(values, 0.95)),
            ),
            graph_nodes=("graph_nodes", "max"),
            graph_edges=("graph_edges", "max"),
            service_call_edges=("service_call_edges", "max"),
        )
        .reset_index()
    )

    metrics = [
        column
        for column in per_seed.columns
        if column not in {"seed", "topology", "controller"}
    ]
    rng = np.random.default_rng(seed)
    summary_rows: list[dict[str, Any]] = []
    for (topology, controller), group in per_seed.groupby(
        ["topology", "controller"], sort=True
    ):
        row: dict[str, Any] = {
            "topology": topology,
            "controller": controller,
            "seeds": int(group["seed"].nunique()),
        }
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            low, high = _bootstrap_mean_ci(values, rng)
            row[metric] = float(values.mean())
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        overhead_row = overhead_summary[
            overhead_summary["topology"] == topology
        ].iloc[0]
        for column in overhead_summary.columns:
            if column != "topology":
                row[column] = float(overhead_row[column])
        summary_rows.append(row)
    return per_seed, pd.DataFrame(summary_rows)


def run_study(
    config: StudyConfig,
    *,
    out_dir: Path | None = None,
) -> Path:
    torch.set_num_threads(1)
    output = out_dir or Path(
        f"storage/logs/topology_sensitivity_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(config.checkpoint)
    agent = load_frozen_agent(checkpoint)
    fingerprint_before = model_fingerprint(agent)

    all_service_rows: list[dict[str, Any]] = []
    all_step_rows: list[dict[str, Any]] = []
    all_overhead_rows: list[dict[str, Any]] = []
    started = time.time()

    for topology in TOPOLOGIES:
        _, visits = call_matrix(topology, config.coupling)
        all_overhead_rows.extend(benchmark_graph_processing(topology, config))
        for seed in config.seeds:
            external, noise = generate_bursty_trace(seed, config.steps)
            for controller in CONTROLLERS:
                service_rows, step_rows = _run_track(
                    topology=topology,
                    controller_name=controller,
                    seed=seed,
                    external_trace=external,
                    noise_trace=noise,
                    visits=visits,
                    agent=agent,
                    config=config,
                )
                all_service_rows.extend(service_rows)
                all_step_rows.extend(step_rows)

    fingerprint_after = model_fingerprint(agent)
    if fingerprint_before != fingerprint_after:
        raise RuntimeError("frozen DDQN policy changed during evaluation")

    services = pd.DataFrame(all_service_rows)
    steps = pd.DataFrame(all_step_rows)
    overhead = pd.DataFrame(all_overhead_rows)
    per_seed, summary = summarize(steps, overhead, seed=config.seeds[0])
    services.to_csv(output / "service_metrics.csv", index=False)
    steps.to_csv(output / "step_metrics.csv", index=False)
    overhead.to_csv(output / "overhead_metrics.csv", index=False)
    per_seed.to_csv(output / "seed_summary.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)

    metadata = {
        "study": "offline five-service topology sensitivity",
        "controllers": list(CONTROLLERS),
        "topologies": {
            topology: topology_edges(topology) for topology in TOPOLOGIES
        },
        "config": asdict(config),
        "paired_traces": True,
        "ddqn_frozen": True,
        "ddqn_fingerprint": fingerprint_before,
        "elapsed_seconds": round(time.time() - started, 3),
        "limitations": [
            "Topology coupling and service dynamics are synthetic.",
            "State-processing timing excludes network and Prometheus scrape RTT.",
            "Kubernetes actuation and scheduling delay are not measured.",
            "Results do not establish performance on a physical CDN deployment.",
        ],
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    return output


def _parse_seeds(value: str) -> tuple[int, ...]:
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run offline five-service topology sensitivity"
    )
    parser.add_argument("--seeds", type=_parse_seeds, default=tuple(range(10)))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--coupling", type=float, default=0.12)
    parser.add_argument("--graph-repeats", type=int, default=100)
    parser.add_argument("--graph-warmups", type=int, default=10)
    parser.add_argument("--checkpoint", type=str, default=StudyConfig.checkpoint)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.seeds = (0,)
        args.steps = 6
        args.graph_repeats = 2
        args.graph_warmups = 1

    config = StudyConfig(
        seeds=tuple(args.seeds),
        steps=args.steps,
        control_interval_seconds=args.interval,
        coupling=args.coupling,
        graph_repeats=args.graph_repeats,
        graph_warmups=args.graph_warmups,
        checkpoint=args.checkpoint,
    )
    run_study(config, out_dir=args.out)


if __name__ == "__main__":
    main()
