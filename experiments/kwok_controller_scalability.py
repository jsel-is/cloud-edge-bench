#!/usr/bin/env python3
"""KWOK control-plane scalability: get → decide → scale.

Stages fake nodes and deployments in an isolated kwokctl cluster, then
measures a sequential per-service decision interval for HPA, frozen MIND,
and Lipschitz MEMOIR using the repository Kubernetes executor. This is not
a QoS or physical-density experiment.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from controllers.adapters.hpa import HPAControllerAdapter
from controllers.executor import KubernetesScalingExecutor
from controllers.safety import SafetyValidator, resolve_replicas
from controllers.types import ControllerAction, Observation
from experiments.kwok_cluster import DEFAULT_CLUSTER, DEFAULT_NAMESPACE, KwokCluster
from experiments.mind_controller_scalability import (
    DEFAULT_CHECKPOINT,
    ACTION_NAMES,
    checkpoint_sha256,
    build_service_inputs,
)
from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import DreamerController, apply_scaling_action
from external_agents.dqn.model import DuelingDDQNAgent

DEFAULT_COUNTS = (1, 5, 10, 25, 50, 100)


def _current_kube_context() -> str | None:
    from kubernetes import config as k8s_config

    try:
        _, active = k8s_config.list_kube_config_contexts()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(active, dict):
        return str(active.get("name") or "") or None
    return str(getattr(active, "name", "") or "") or None


def _load_kube_context(context: str) -> None:
    from kubernetes import config as k8s_config

    k8s_config.load_kube_config(context=context)


def _restore_kube_context(context: str | None) -> None:
    if not context:
        return
    subprocess.run(
        ["kubectl", "config", "use-context", context],
        check=False,
        capture_output=True,
        text=True,
    )


def _observation(service: str, row: dict[str, Any]) -> Observation:
    return Observation(
        experiment_id="kwok-controller-scalability",
        timestamp="",
        observation_type="raw",
        observation={
            "metadata": {
                "services": [row],
                "nodes": [{"cpu_pct": 50.0}],
            }
        },
        action_space={
            "target_services": [service],
            "min_replicas": 1,
            "max_replicas": 10,
            "target_cpu_util_pct": 70,
        },
    )


def _workloads(namespace: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "namespace": namespace,
        "services": [
            {
                "service": row["name"],
                "running_pods": row["running_pods"],
                "pod_count": row["pod_count"],
            }
            for row in rows
        ],
        "nodes": [{"capacity_pods": 110, "running_pods": 20} for _ in range(6)],
    }


def run_controller_interval(
    *,
    controller_id: str,
    decide: Callable[[str, dict[str, Any]], ControllerAction],
    executor: KubernetesScalingExecutor,
    namespace: str,
    rows: list[dict[str, Any]],
) -> dict[str, int]:
    validator = SafetyValidator()
    validator.set_active_controller(controller_id)
    config = {
        "target_namespace": namespace,
        "target_services": [row["name"] for row in rows],
        "min_replicas": 1,
        "max_replicas": 10,
        "cooldown_seconds": 0,
    }
    workloads = _workloads(namespace, rows)
    accepted = 0
    scaled = 0
    for row in rows:
        service = str(row["name"])
        current = executor.get_replicas(namespace, service)
        row["running_pods"] = current
        row["pod_count"] = current
        action = decide(service, row)
        resolved = resolve_replicas(action, current, 1, 10)
        result = validator.validate(
            action,
            config,
            workloads,
            current_replicas=current,
            resolved_replicas=resolved,
            requesting_controller_id=controller_id,
            mode="active",
        )
        apply = executor.apply(
            namespace,
            action,
            resolved if result.valid else current,
            controller_id,
            dry_run=not result.valid,
        )
        accepted += int(result.valid and apply.accepted)
        scaled += int(apply.accepted and apply.old_replicas != apply.new_replicas)
    return {"accepted": accepted, "scaled": scaled}


def mind_decider(agent: DuelingDDQNAgent, states: dict[str, np.ndarray]):
    def decide(service: str, row: dict[str, Any]) -> ControllerAction:
        del row
        action_index = agent.act(states[service])
        return ControllerAction(
            action=ACTION_NAMES[action_index],
            target_service=service,
            metadata={"source": "mind"},
        )

    return decide


def hpa_decider(services: list[str]) -> Callable[[str, dict[str, Any]], ControllerAction]:
    adapter = HPAControllerAdapter(
        {
            "target_namespace": DEFAULT_NAMESPACE,
            "target_services": services,
            "min_replicas": 1,
            "max_replicas": 10,
            "target_cpu_util_pct": 70,
        }
    )

    def decide(service: str, row: dict[str, Any]) -> ControllerAction:
        return adapter.act(_observation(service, row))

    return decide


def memoir_decider(controller: DreamerController):
    def decide(service: str, row: dict[str, Any]) -> ControllerAction:
        obs = np.asarray(
            [
                row["cpu_pct"] / 100.0,
                row["memory_pct"] / 100.0,
                row["running_pods"] / 10.0,
                min(1.0, row["cpu_pct"] / 100.0),
                *([0.5] * 12),
                1.0,
                10.0,
                0.4,
                0.3,
                0.3,
            ],
            dtype=np.float32,
        )
        action_idx = controller.act(obs, explore=False)
        replicas = apply_scaling_action(action_idx, int(row["running_pods"]), 1, 10)
        return ControllerAction(
            action=ACTION_NAMES[action_idx],
            target_service=service,
            replicas=replicas,
            metadata={"source": "memoir"},
        )

    return decide


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for (controller, count), frame in raw.groupby(
        ["controller", "managed_services"], sort=True
    ):
        values = frame["interval_ms"].to_numpy(dtype=float)
        records.append(
            {
                "controller": controller,
                "managed_services": int(count),
                "samples": len(values),
                "interval_ms_mean": float(values.mean()),
                "interval_ms_p95": float(np.quantile(values, 0.95)),
                "per_service_ms_mean": float(frame["per_service_ms"].mean()),
                "accepted_actions": int(frame["accepted_actions"].mean()),
                "scaled_actions": int(frame["scaled_actions"].mean()),
            }
        )
    return pd.DataFrame(records)


def write_figure(out_dir: Path, summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)
    colors = {"hpa": "#4C78A8", "mind": "#E45756", "memoir": "#72B7B2"}
    for axis, metric, ylabel in (
        (axes[0], "interval_ms_mean", "Mean interval (ms)"),
        (axes[1], "per_service_ms_mean", "Per-service cost (ms)"),
    ):
        for controller, frame in summary.groupby("controller"):
            frame = frame.sort_values("managed_services")
            axis.plot(
                frame["managed_services"],
                frame[metric],
                marker="o",
                label=str(controller).upper(),
                color=colors.get(str(controller), "black"),
            )
        axis.set_xlabel("Managed services (N)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3, linewidth=0.5)
    axes[0].legend(frameon=False)
    fig.savefig(out_dir / "kwok_controller_scalability.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "kwok_controller_scalability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(
    *,
    counts: tuple[int, ...] = DEFAULT_COUNTS,
    repeats: int = 20,
    warmups: int = 2,
    seed: int = 42,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    out_dir: Path,
    cluster_name: str = DEFAULT_CLUSTER,
    namespace: str = DEFAULT_NAMESPACE,
    keep_cluster: bool = False,
    require_checkpoint: bool = True,
) -> Path:
    previous_context = _current_kube_context()
    cluster = KwokCluster(name=cluster_name, namespace=namespace)
    cluster.create()
    subprocess.run(
        ["kubectl", "config", "use-context", cluster.context()],
        check=True,
        capture_output=True,
        text=True,
    )
    from kubernetes import client as k8s_client
    from kubernetes import config as k8s_config

    api_client = k8s_config.new_client_from_config(context=cluster.context())
    executor = KubernetesScalingExecutor(k8s_apps=k8s_client.AppsV1Api(api_client))

    torch.set_num_threads(1)
    agent = DuelingDDQNAgent(observation_dim=256, action_dim=3, device="cpu")
    checkpoint_loaded = False
    if checkpoint.exists():
        agent.load(str(checkpoint))
        checkpoint_loaded = True
    elif require_checkpoint:
        raise FileNotFoundError(f"Frozen MIND checkpoint not found: {checkpoint}")
    agent.epsilon = 0.0
    agent.policy_net.eval()
    memoir = DreamerController(
        obs_dim=21,
        config=MemoirConfig(
            lipschitz_world_model=True,
            imagination_decision_margin=0.05,
            device="cpu",
        ),
    )
    memoir.epsilon = 0.0

    rows_out: list[dict[str, Any]] = []
    try:
        for count in counts:
            services = cluster.stage(count)
            _, states, service_rows = build_service_inputs(
                count, observation_dim=agent.obs_dim, seed=seed
            )
            state_map = dict(zip(services, states, strict=True))
            for row, service in zip(service_rows, services, strict=True):
                row["name"] = service
            deciders = {
                "hpa": hpa_decider(services),
                "mind": mind_decider(agent, state_map),
                "memoir": memoir_decider(memoir),
            }
            for controller, decide in deciders.items():
                for _ in range(warmups):
                    run_controller_interval(
                        controller_id=controller,
                        decide=decide,
                        executor=executor,
                        namespace=namespace,
                        rows=service_rows,
                    )
                for repeat in range(repeats):
                    started = time.perf_counter()
                    stats = run_controller_interval(
                        controller_id=controller,
                        decide=decide,
                        executor=executor,
                        namespace=namespace,
                        rows=service_rows,
                    )
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    rows_out.append(
                        {
                            "controller": controller,
                            "managed_services": count,
                            "repeat": repeat,
                            "interval_ms": elapsed_ms,
                            "per_service_ms": elapsed_ms / count,
                            "accepted_actions": stats["accepted"],
                            "scaled_actions": stats["scaled"],
                        }
                    )
    finally:
        if not keep_cluster:
            cluster.delete()
        _restore_kube_context(previous_context)

    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows_out)
    summary = summarize(raw)
    raw.to_csv(out_dir / "kwok_overhead_raw.csv", index=False)
    summary.to_csv(out_dir / "kwok_overhead_summary.csv", index=False)
    write_figure(out_dir, summary)
    metadata = {
        "study": "KWOK control-plane sequential decision scalability",
        "counts": list(counts),
        "repeats": repeats,
        "warmups": warmups,
        "cluster": cluster_name,
        "namespace": namespace,
        "checkpoint_loaded": checkpoint_loaded,
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "python": sys.version,
        "platform": platform.platform(),
        "limitations": [
            "KWOK fakes kubelets; no real application traffic or node contention.",
            "Uses the repository executor, which lists all deployments per replica read.",
            "HPA is the in-process utilization-formula baseline, not a native HPA CR.",
        ],
    }
    (out_dir / "kwok_overhead_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    return out_dir


def _parse_counts(value: str) -> tuple[int, ...]:
    parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("counts must be comma-separated positive integers")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="KWOK MIND/HPA/MEMOIR control-plane scale test")
    parser.add_argument("--counts", type=_parse_counts, default=DEFAULT_COUNTS)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("storage/logs/suites/kwok_controller_scalability"),
    )
    parser.add_argument("--cluster", default=DEFAULT_CLUSTER)
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--keep-cluster", action="store_true")
    parser.add_argument("--allow-random-weights", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        counts=tuple(args.counts),
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        checkpoint=args.checkpoint,
        out_dir=args.out,
        cluster_name=args.cluster,
        namespace=args.namespace,
        keep_cluster=args.keep_cluster,
        require_checkpoint=not args.allow_random_weights,
    )


if __name__ == "__main__":
    main()
