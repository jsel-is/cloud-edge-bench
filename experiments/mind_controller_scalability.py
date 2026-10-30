#!/usr/bin/env python3
"""CPU scalability of frozen MIND and the HPA-formula baseline.

Each measured interval sequentially performs action selection and feasibility
validation for every managed service. This is a computational benchmark only;
it does not contact Kubernetes or include telemetry/network latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from controllers.adapters.hpa import HPAControllerAdapter
from controllers.safety import SafetyValidator, resolve_replicas
from controllers.types import ControllerAction, Observation
from external_agents.dqn.model import DuelingDDQNAgent

DEFAULT_COUNTS = (1, 5, 10, 25, 50, 100)
DEFAULT_CHECKPOINT = Path(
    "storage/logs/agents/dueling_ddqn/checkpoint.pt"
)
ACTION_NAMES = ("scale_down", "maintain", "scale_up")


def checkpoint_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_service_inputs(
    count: int, *, observation_dim: int, seed: int
) -> tuple[list[str], list[np.ndarray], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed + count)
    services = [f"service-{index}" for index in range(count)]
    states = [
        rng.normal(size=observation_dim).astype(np.float32)
        for _ in services
    ]
    rows = [
        {
            "name": service,
            "cpu_pct": float(rng.uniform(20, 95)),
            "memory_pct": float(rng.uniform(20, 90)),
            "running_pods": int(rng.integers(1, 6)),
            "pod_count": int(rng.integers(1, 6)),
        }
        for service in services
    ]
    for row in rows:
        row["load_score"] = row["cpu_pct"] + row["memory_pct"]
        row["pod_count"] = row["running_pods"]
    return services, states, rows


def _workloads(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "namespace": "cloud-edge-bench",
        "services": [
            {
                "service": row["name"],
                "running_pods": row["running_pods"],
                "pod_count": row["pod_count"],
            }
            for row in rows
        ],
        "nodes": [
            {"capacity_pods": 110, "running_pods": 20}
            for _ in range(6)
        ],
    }


def _observation(
    service: str, state: np.ndarray, row: dict[str, Any]
) -> Observation:
    return Observation(
        experiment_id="mind-controller-scalability",
        timestamp="",
        observation_type="embedding",
        observation={
            "embedding": state.tolist(),
            "metadata": {
                "services": [row],
                "nodes": [{"cpu_pct": 50.0}],
            },
        },
        action_space={
            "target_services": [service],
            "min_replicas": 1,
            "max_replicas": 10,
            "target_cpu_util_pct": 70,
        },
    )


def run_mind_interval(
    agent: DuelingDDQNAgent,
    services: list[str],
    states: list[np.ndarray],
    rows: list[dict[str, Any]],
) -> int:
    validator = SafetyValidator()
    validator.set_active_controller("dueling_ddqn")
    workloads = _workloads(rows)
    accepted = 0
    config = {
        "target_namespace": "cloud-edge-bench",
        "target_services": services,
        "min_replicas": 1,
        "max_replicas": 10,
        "cooldown_seconds": 0,
    }
    for service, state, row in zip(services, states, rows, strict=True):
        action_index = agent.act(state)
        action = ControllerAction(
            action=ACTION_NAMES[action_index],
            target_service=service,
            metadata={"source": "mind"},
        )
        current = int(row["running_pods"])
        resolved = resolve_replicas(action, current, 1, 10)
        result = validator.validate(
            action,
            config,
            workloads,
            current_replicas=current,
            resolved_replicas=resolved,
            requesting_controller_id="dueling_ddqn",
            mode="dry-run",
        )
        accepted += int(result.valid)
    return accepted


def run_hpa_interval(
    services: list[str],
    states: list[np.ndarray],
    rows: list[dict[str, Any]],
) -> int:
    del states
    adapter = HPAControllerAdapter(
        {
            "target_namespace": "cloud-edge-bench",
            "target_services": services,
            "min_replicas": 1,
            "max_replicas": 10,
            "target_cpu_util_pct": 70,
        }
    )
    validator = SafetyValidator()
    validator.set_active_controller("hpa")
    workloads = _workloads(rows)
    accepted = 0
    for service, row in zip(services, rows, strict=True):
        observation = _observation(
            service,
            np.zeros(1, dtype=np.float32),
            row,
        )
        action = adapter.act(observation)
        current = int(row["running_pods"])
        resolved = resolve_replicas(action, current, 1, 10)
        result = validator.validate(
            action,
            {
                "target_namespace": "cloud-edge-bench",
                "target_services": services,
                "min_replicas": 1,
                "max_replicas": 10,
                "cooldown_seconds": 0,
            },
            workloads,
            current_replicas=current,
            resolved_replicas=resolved,
            requesting_controller_id="hpa",
            mode="dry-run",
        )
        accepted += int(result.valid)
    return accepted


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
                "per_service_ms_mean": float(
                    frame["per_service_ms"].mean()
                ),
                "accepted_actions": int(frame["accepted_actions"].min()),
            }
        )
    return pd.DataFrame(records)


def run_benchmark(
    *,
    counts: tuple[int, ...] = DEFAULT_COUNTS,
    repeats: int = 100,
    warmups: int = 10,
    seed: int = 42,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    out_dir: Path,
    require_checkpoint: bool = True,
) -> Path:
    torch.set_num_threads(1)
    agent = DuelingDDQNAgent(
        observation_dim=256, action_dim=3, device="cpu"
    )
    checkpoint_loaded = False
    if checkpoint.exists():
        agent.load(str(checkpoint))
        checkpoint_loaded = True
    elif require_checkpoint:
        raise FileNotFoundError(
            f"Frozen MIND checkpoint not found: {checkpoint}"
        )
    agent.epsilon = 0.0
    agent.policy_net.eval()

    rows: list[dict[str, Any]] = []
    for count in counts:
        services, states, service_rows = build_service_inputs(
            count, observation_dim=agent.obs_dim, seed=seed
        )
        functions = {
            "mind": lambda: run_mind_interval(
                agent, services, states, service_rows
            ),
            "hpa": lambda: run_hpa_interval(
                services, states, service_rows
            ),
        }
        for controller, function in functions.items():
            for _ in range(warmups):
                function()
            for repeat in range(repeats):
                started = time.perf_counter()
                accepted = function()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                rows.append(
                    {
                        "controller": controller,
                        "managed_services": count,
                        "repeat": repeat,
                        "interval_ms": elapsed_ms,
                        "per_service_ms": elapsed_ms / count,
                        "accepted_actions": accepted,
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    raw.to_csv(out_dir / "controller_overhead_raw.csv", index=False)
    summary.to_csv(
        out_dir / "controller_overhead_summary.csv", index=False
    )
    metadata = {
        "study": "sequential per-service CPU decision overhead",
        "counts": list(counts),
        "repeats": repeats,
        "warmups": warmups,
        "seed": seed,
        "checkpoint": str(checkpoint),
        "checkpoint_loaded": checkpoint_loaded,
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "greedy_evaluation": True,
        "training_enabled": False,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "limitations": [
            "CPU-only local benchmark.",
            "Excludes telemetry, network, and Kubernetes actuation latency.",
            "HPA is the repository utilization-formula baseline, not a native HPA CR.",
        ],
    }
    (out_dir / "controller_overhead_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    print(summary.to_string(index=False))
    return out_dir


def _parse_counts(value: str) -> tuple[int, ...]:
    parsed = tuple(
        int(item.strip()) for item in value.split(",") if item.strip()
    )
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError(
            "counts must be comma-separated positive integers"
        )
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark sequential MIND/HPA per-service decisions"
    )
    parser.add_argument("--counts", type=_parse_counts, default=DEFAULT_COUNTS)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "storage/logs/suites/mind_vs_hpa_controller_scalability"
        ),
    )
    parser.add_argument(
        "--allow-random-weights",
        action="store_true",
        help="Permit a timing-only run if no checkpoint exists",
    )
    args = parser.parse_args()
    run_benchmark(
        counts=tuple(args.counts),
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        checkpoint=args.checkpoint,
        out_dir=args.out,
        require_checkpoint=not args.allow_random_weights,
    )


if __name__ == "__main__":
    main()
