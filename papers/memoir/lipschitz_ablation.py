"""Same-traffic ablation: Lipschitz+margin Dreamer vs unconstrained Dreamer.

Demand traces are generated once and replayed for both arms. Guidance is the
fixed default vector so the only treatment is world-model Lipschitz constraints
plus the imagination decision margin.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import DreamerController, apply_scaling_action, delta_to_action
from papers.memoir.eval_runner import (
    HPA_CONFIG,
    SimState,
    observation_from_state,
    simulate_environment,
    _scenario_demand_profile,
)
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.reward import compute_reward
from papers.memoir.state import build_controller_state

VARIANT_LABELS = {
    "unconstrained": "Unconstrained",
    "lipschitz": "Lipschitz + margin",
}
VARIANT_COLORS = {
    "unconstrained": "#4C78A8",
    "lipschitz": "#E45756",
}
DEFAULT_SCENARIOS = (
    "normal",
    "bursty_iot",
    "flash_crowd",
    "cloud_overload",
)


def _controller_config(out_dir: Path, *, lipschitz: bool, margin: float) -> MemoirConfig:
    return MemoirConfig(
        data_dir=out_dir,
        default_imin=int(HPA_CONFIG["min_replicas"]),
        default_imax=int(HPA_CONFIG["max_replicas"]),
        lipschitz_world_model=lipschitz,
        imagination_decision_margin=margin,
        batch_size=8,
        sequence_length=6,
        burn_in_steps=2,
        train_every=2,
        world_model_warmup=80,
    )


def build_demand_schedule(
    *,
    episodes: int,
    steps: int,
    scenarios: tuple[str, ...],
    seed: int,
) -> tuple[list[str], list[list[float]]]:
    """Deterministic demand traces shared by both ablation arms."""
    names = [scenarios[episode % len(scenarios)] for episode in range(episodes)]
    traces: list[list[float]] = []
    for episode, scenario in enumerate(names):
        rng = np.random.default_rng(seed + 1000 * episode)
        traces.append(
            [
                _scenario_demand_profile(scenario, step, steps, rng)
                for step in range(steps)
            ]
        )
    return names, traces


def run_variant(
    *,
    variant: str,
    lipschitz: bool,
    margin: float,
    scenarios: list[str],
    demands: list[list[float]],
    seed: int,
    out_dir: Path,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _controller_config(out_dir, lipschitz=lipschitz, margin=margin)
    cfg.ensure_dirs()
    np.random.seed(seed)
    controller = DreamerController(obs_dim=21, config=cfg)
    guidance = StrategicGuidance(
        imin=int(HPA_CONFIG["min_replicas"]),
        imax=int(HPA_CONFIG["max_replicas"]),
        source="default",
    )
    env_rng = np.random.default_rng(seed + 17)
    steps_per_episode = len(demands[0])
    episode_rows: list[dict[str, Any]] = []
    step_path = out_dir / "step_metrics.csv"
    fields = [
        "episode",
        "step",
        "scenario",
        "variant",
        "demand",
        "p95_ms",
        "success_pct",
        "replicas",
        "action",
        "replica_change",
        "reward",
    ]
    with step_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode, (scenario, demand_trace) in enumerate(zip(scenarios, demands, strict=True)):
            state = SimState(
                replicas=2,
                demand=demand_trace[0],
                cpu_pct=50.0,
                mem_pct=40.0,
                p95_ms=80.0,
                success_pct=99.0,
            )
            controller.reset_latent()
            p95s: list[float] = []
            succs: list[float] = []
            reps: list[int] = []
            rewards: list[float] = []
            churn = 0
            for step, demand in enumerate(demand_trace):
                state = simulate_environment(state, demand, env_rng)
                observation = observation_from_state(state, scenario, episode)
                obs = build_controller_state(observation, "frontend", guidance)[:21]
                action_idx = controller.act(obs, explore=True)
                replicas_before = state.replicas
                new_replicas = apply_scaling_action(
                    action_idx,
                    replicas_before,
                    min_replicas=guidance.imin,
                    max_replicas=guidance.imax,
                )
                delta = int(np.clip(new_replicas - replicas_before, -1, 1))
                action_idx = delta_to_action(delta)
                state.replicas = new_replicas
                state = simulate_environment(state, demand, env_rng)
                next_observation = observation_from_state(state, scenario, episode)
                next_obs = build_controller_state(
                    next_observation, "frontend", guidance
                )[:21]
                reward = compute_reward(
                    next_observation,
                    delta,
                    replicas_before=replicas_before,
                    replicas_after=new_replicas,
                    guidance=guidance,
                    target_service="frontend",
                    config=cfg,
                )
                controller.push(
                    obs,
                    action_idx,
                    reward,
                    next_obs,
                    done=step == steps_per_episode - 1,
                )
                writer.writerow(
                    {
                        "episode": episode,
                        "step": step,
                        "scenario": scenario,
                        "variant": variant,
                        "demand": round(demand, 4),
                        "p95_ms": round(state.p95_ms, 2),
                        "success_pct": round(state.success_pct, 3),
                        "replicas": state.replicas,
                        "action": ("scale_down", "maintain", "scale_up")[action_idx],
                        "replica_change": int(abs(delta) > 0),
                        "reward": round(reward, 5),
                    }
                )
                p95s.append(state.p95_ms)
                succs.append(state.success_pct)
                reps.append(int(state.replicas))
                rewards.append(reward)
                churn += int(abs(delta) > 0)
            episode_rows.append(
                {
                    "episode": episode,
                    "scenario": scenario,
                    "variant": variant,
                    "mean_p95_ms": round(float(np.mean(p95s)), 3),
                    "p95_of_p95_ms": round(float(np.quantile(p95s, 0.95)), 3),
                    "mean_success_pct": round(float(np.mean(succs)), 3),
                    "mean_replicas": round(float(np.mean(reps)), 3),
                    "replica_changes": churn,
                    "replica_change_rate_pct": round(
                        100.0 * churn / max(steps_per_episode, 1), 3
                    ),
                    "mean_reward": round(float(np.mean(rewards)), 5),
                }
            )

    with (out_dir / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(episode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(episode_rows)
    (out_dir / "variant_meta.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "lipschitz_world_model": lipschitz,
                "imagination_decision_margin": margin,
                "seed": seed,
                "transition_lipschitz": controller.estimate_transition_lipschitz(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return episode_rows


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "episodes": len(rows),
        "mean_p95_ms": round(float(np.mean([row["mean_p95_ms"] for row in rows])), 3),
        "p95_of_episode_p95_ms": round(
            float(np.quantile([row["p95_of_p95_ms"] for row in rows], 0.95)), 3
        ),
        "mean_success_pct": round(
            float(np.mean([row["mean_success_pct"] for row in rows])), 3
        ),
        "mean_replicas": round(float(np.mean([row["mean_replicas"] for row in rows])), 3),
        "total_replica_changes": int(sum(row["replica_changes"] for row in rows)),
        "mean_replica_change_rate_pct": round(
            float(np.mean([row["replica_change_rate_pct"] for row in rows])), 3
        ),
        "mean_reward": round(float(np.mean([row["mean_reward"] for row in rows])), 5),
    }


def write_figure(out_dir: Path, summaries: dict[str, dict[str, Any]]) -> None:
    variants = ["unconstrained", "lipschitz"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)
    panels = (
        ("mean_p95_ms", "Mean P95 latency (ms)"),
        ("mean_replica_change_rate_pct", "Replica-change rate (%)"),
    )
    x = np.arange(len(variants))
    for axis, (metric, ylabel) in zip(axes, panels, strict=True):
        values = [float(summaries[variant][metric]) for variant in variants]
        axis.bar(
            x,
            values,
            color=[VARIANT_COLORS[variant] for variant in variants],
            edgecolor="black",
            linewidth=0.4,
        )
        axis.set_xticks(x, [VARIANT_LABELS[variant] for variant in variants])
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.3, linewidth=0.5)
    fig.savefig(out_dir / "memoir_lipschitz_ablation.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "memoir_lipschitz_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_ablation(
    *,
    episodes: int = 16,
    steps: int = 60,
    seed: int = 42,
    margin: float = 0.05,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    root = out_dir or Path(
        f"storage/logs/agents/memoir/lipschitz_ablation_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    root.mkdir(parents=True, exist_ok=True)
    scenarios, demands = build_demand_schedule(
        episodes=episodes,
        steps=steps,
        scenarios=DEFAULT_SCENARIOS,
        seed=seed,
    )
    started = time.time()
    results = {
        "unconstrained": run_variant(
            variant="unconstrained",
            lipschitz=False,
            margin=0.0,
            scenarios=scenarios,
            demands=demands,
            seed=seed,
            out_dir=root / "unconstrained",
        ),
        "lipschitz": run_variant(
            variant="lipschitz",
            lipschitz=True,
            margin=margin,
            scenarios=scenarios,
            demands=demands,
            seed=seed,
            out_dir=root / "lipschitz",
        ),
    }
    summaries = {name: _summarize(rows) for name, rows in results.items()}
    write_figure(root, summaries)
    delta = {
        "mean_p95_ms": round(
            summaries["lipschitz"]["mean_p95_ms"] - summaries["unconstrained"]["mean_p95_ms"],
            3,
        ),
        "mean_replica_change_rate_pct": round(
            summaries["lipschitz"]["mean_replica_change_rate_pct"]
            - summaries["unconstrained"]["mean_replica_change_rate_pct"],
            3,
        ),
        "mean_success_pct": round(
            summaries["lipschitz"]["mean_success_pct"]
            - summaries["unconstrained"]["mean_success_pct"],
            3,
        ),
    }
    report = {
        "out_dir": str(root),
        "episodes": episodes,
        "steps_per_episode": steps,
        "seed": seed,
        "shared_scenarios": scenarios,
        "elapsed_seconds": round(time.time() - started, 1),
        "variants": summaries,
        "lipschitz_minus_unconstrained": delta,
        "note": (
            "Simulated same-demand ablation. Not a live cluster result. "
            "HPA is not in this comparison."
        ),
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MEMOIR Lipschitz same-traffic ablation")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    run_ablation(
        episodes=args.episodes,
        steps=args.steps,
        seed=args.seed,
        margin=args.margin,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
