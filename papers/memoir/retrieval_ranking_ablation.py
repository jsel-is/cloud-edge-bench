"""MEMOIR-only ablation: quality-aware retrieval vs similarity-only ranking.

Holds fixed: Dreamer RL controller, LLM model/prompt path, Top-K, workload
scenario sequence, seed, and train/eval budget. Only ``retrieval_ranking``
changes between arms.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np

from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import DreamerController, apply_scaling_action, delta_to_action
from papers.memoir.eval_runner import (
    HPA_CONFIG,
    SCENARIOS,
    SimState,
    metrics_from_state,
    observation_from_state,
    simulate_environment,
    _scenario_demand_profile,
)
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.llm_supervisor import LLMSupervisor
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.reward import compute_reward
from papers.memoir.state import (
    build_cognitive_context,
    build_controller_state,
    build_memory_embedding,
)

Ranking = Literal["quality_aware", "similarity"]

RANKING_LABELS = {
    "quality_aware": "MEMOIR (quality-aware retrieval)",
    "similarity": "MEMOIR (similarity-only retrieval)",
}
RANKING_COLORS = {
    "quality_aware": "#1f4e79",
    "similarity": "#c45c26",
}


def _resolve_scenario(scenario_mode: str, episode: int) -> str:
    key = (scenario_mode or "normal").strip().lower()
    if key in {"all", "experiments", "suite", "*"}:
        return SCENARIOS[episode % len(SCENARIOS)]
    return scenario_mode


def _run_arm(
    *,
    ranking: Ranking,
    episodes: int,
    steps_per_episode: int,
    llm_every: int,
    top_k: int,
    seed: int,
    scenario_mode: str,
    out_dir: Path,
    llm_model: str,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = MemoirConfig(
        data_dir=out_dir,
        llm_model=llm_model,
        top_k=top_k,
        retrieval_ranking=ranking,
        default_imax=int(HPA_CONFIG["max_replicas"]),
        default_imin=int(HPA_CONFIG["min_replicas"]),
    )
    cfg.ensure_dirs()
    rng = np.random.default_rng(seed)
    controller = DreamerController(obs_dim=21, config=cfg)
    memory = OrchestrationMemory(cfg)
    supervisor = LLMSupervisor(cfg)
    guidance = StrategicGuidance(
        imin=int(HPA_CONFIG["min_replicas"]),
        imax=int(HPA_CONFIG["max_replicas"]),
        source="default",
    )

    ep_rows: list[dict[str, Any]] = []
    step_path = out_dir / "step_metrics.csv"
    ep_path = out_dir / "episode_metrics.csv"
    step_fields = [
        "episode",
        "step",
        "scenario",
        "ranking",
        "demand",
        "reward",
        "p95_ms",
        "success_pct",
        "cpu_pct",
        "mem_pct",
        "replicas",
        "memoir_action",
        "quality_z",
        "efficiency",
        "sla_violation",
        "guidance_source",
        "retrieved_count",
        "mean_retrieved_z",
        "mean_retrieval_similarity",
        "train_loss",
        "actor_loss",
    ]
    with step_path.open("w", newline="") as sf:
        step_w = csv.DictWriter(sf, fieldnames=step_fields)
        step_w.writeheader()

        for ep in range(episodes):
            scenario = _resolve_scenario(scenario_mode, ep)
            state = SimState(
                replicas=2,
                demand=1.5,
                cpu_pct=50.0,
                mem_pct=40.0,
                p95_ms=80.0,
                success_pct=99.0,
            )
            controller.reset_latent()
            rewards: list[float] = []
            p95s: list[float] = []
            succs: list[float] = []
            effs: list[float] = []
            zs: list[float] = []
            reps: list[int] = []
            mean_ret_z: list[float] = []
            mean_ret_sim: list[float] = []
            train_losses: list[float] = []
            actor_losses: list[float] = []
            viols = 0
            churn = 0
            llm_called = 0
            last_retrieved_count = 0

            for step in range(steps_per_episode):
                demand = _scenario_demand_profile(scenario, step, steps_per_episode, rng)
                state = simulate_environment(state, demand, rng)
                observation = observation_from_state(state, scenario, ep)

                mem_emb = build_memory_embedding(
                    observation, "frontend", dim=cfg.memory_dim
                )
                retrieved = memory.retrieve(mem_emb)
                last_retrieved_count = len(retrieved)
                cognitive = build_cognitive_context(observation, "frontend", retrieved)
                cognitive["scenario"] = scenario
                cognitive["episode"] = ep
                cognitive["retrieval_ranking"] = ranking

                # Same LLM cadence / prompt path as the standard ablation.
                if step == 0 and (
                    ep % max(1, llm_every) == 0 or guidance.source == "default"
                ):
                    try:
                        guidance = supervisor.generate(
                            cognitive, max_replicas=int(HPA_CONFIG["max_replicas"])
                        )
                        llm_called = 1
                    except Exception:  # noqa: BLE001
                        guidance = supervisor._fallback(
                            cognitive, int(HPA_CONFIG["max_replicas"])
                        )
                elif step == 0:
                    guidance = supervisor.maybe_refresh(
                        cognitive,
                        max_replicas=int(HPA_CONFIG["max_replicas"]),
                        force=False,
                    )

                guidance.imin = max(int(HPA_CONFIG["min_replicas"]), guidance.imin)
                guidance.imax = min(
                    int(HPA_CONFIG["max_replicas"]), max(guidance.imax, guidance.imin)
                )

                obs = build_controller_state(observation, "frontend", guidance)
                if obs.shape[0] < 21:
                    obs = np.pad(obs, (0, 21 - obs.shape[0]))
                else:
                    obs = obs[:21]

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
                action_name = ("scale_down", "maintain", "scale_up")[action_idx]

                state.replicas = new_replicas
                state = simulate_environment(state, demand, rng)
                next_observation = observation_from_state(state, scenario, ep)
                next_obs = build_controller_state(
                    next_observation, "frontend", guidance
                )
                if next_obs.shape[0] < 21:
                    next_obs = np.pad(next_obs, (0, 21 - next_obs.shape[0]))
                else:
                    next_obs = next_obs[:21]

                reward = compute_reward(
                    next_observation,
                    delta,
                    replicas_before=replicas_before,
                    replicas_after=new_replicas,
                    guidance=guidance,
                    target_service="frontend",
                    config=cfg,
                )
                train_stats = controller.push(
                    obs,
                    action_idx,
                    reward,
                    next_obs,
                    done=step == steps_per_episode - 1,
                )
                if train_stats:
                    train_losses.append(train_stats["loss"])
                    if train_stats.get("actor_updated", 0.0):
                        actor_losses.append(train_stats["actor_loss"])

                m = metrics_from_state(state, replicas_before)
                memory.add(
                    mem_emb,
                    action_idx,
                    m["quality_z"],
                    metadata={
                        "episode": ep,
                        "scenario": scenario,
                        "reward": reward,
                        "ranking": ranking,
                    },
                )

                if retrieved:
                    query = np.asarray(mem_emb, dtype=np.float32)
                    query = query / (float(np.linalg.norm(query)) + 1e-8)
                    sims = [
                        float(np.dot(query, np.asarray(it.state, dtype=np.float32)))
                        for it in retrieved
                    ]
                    ret_z = float(np.mean([it.quality for it in retrieved]))
                    ret_sim = float(np.mean(sims))
                else:
                    ret_z = 0.0
                    ret_sim = 0.0

                step_w.writerow(
                    {
                        "episode": ep,
                        "step": step,
                        "scenario": scenario,
                        "ranking": ranking,
                        "demand": round(demand, 4),
                        "reward": round(reward, 5),
                        "p95_ms": round(state.p95_ms, 2),
                        "success_pct": round(state.success_pct, 3),
                        "cpu_pct": round(state.cpu_pct, 2),
                        "mem_pct": round(state.mem_pct, 2),
                        "replicas": state.replicas,
                        "memoir_action": action_name,
                        "quality_z": round(m["quality_z"], 5),
                        "efficiency": round(m["efficiency"], 5),
                        "sla_violation": int(m["sla_violation"]),
                        "guidance_source": guidance.source,
                        "retrieved_count": last_retrieved_count,
                        "mean_retrieved_z": round(ret_z, 5),
                        "mean_retrieval_similarity": round(ret_sim, 5),
                        "train_loss": (
                            round(train_stats["loss"], 6) if train_stats else ""
                        ),
                        "actor_loss": (
                            round(train_stats["actor_loss"], 6) if train_stats else ""
                        ),
                    }
                )
                rewards.append(reward)
                p95s.append(state.p95_ms)
                succs.append(state.success_pct)
                effs.append(float(m["efficiency"]))
                zs.append(float(m["quality_z"]))
                reps.append(int(state.replicas))
                mean_ret_z.append(ret_z)
                mean_ret_sim.append(ret_sim)
                viols += int(m["sla_violation"])
                churn += int(abs(delta) > 0)

            ep_rows.append(
                {
                    "episode": ep,
                    "scenario": scenario,
                    "ranking": ranking,
                    "steps": steps_per_episode,
                    "mean_reward": round(float(np.mean(rewards)), 5),
                    "total_reward": round(float(np.sum(rewards)), 5),
                    "mean_p95_ms": round(float(np.mean(p95s)), 3),
                    "mean_success_pct": round(float(np.mean(succs)), 3),
                    "mean_efficiency": round(float(np.mean(effs)), 5),
                    "mean_quality_z": round(float(np.mean(zs)), 5),
                    "mean_replicas": round(float(np.mean(reps)), 3),
                    "sla_violation_rate": round(viols / max(steps_per_episode, 1), 5),
                    "replica_churn": churn,
                    "guidance_source": guidance.source,
                    "llm_called": llm_called,
                    "memory_size": len(memory),
                    "retrieved_count": last_retrieved_count,
                    "mean_retrieved_z": round(float(np.mean(mean_ret_z)), 5),
                    "mean_retrieval_similarity": round(float(np.mean(mean_ret_sim)), 5),
                    "mean_train_loss": (
                        round(float(np.mean(train_losses)), 6) if train_losses else ""
                    ),
                    "mean_actor_loss": (
                        round(float(np.mean(actor_losses)), 6) if actor_losses else ""
                    ),
                }
            )
            if (ep + 1) % 20 == 0 or ep == 0:
                print(
                    f"[{ranking}] episode {ep + 1}/{episodes} scenario={scenario} "
                    f"reward={ep_rows[-1]['mean_reward']:.3f} "
                    f"p95={ep_rows[-1]['mean_p95_ms']:.1f} "
                    f"ret_z={ep_rows[-1]['mean_retrieved_z']:.3f} "
                    f"memory={len(memory)}",
                    flush=True,
                )

    with ep_path.open("w", newline="") as ef:
        w = csv.DictWriter(ef, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)

    controller.save(str(out_dir / "checkpoint.pt"))
    memory.save(out_dir / "memory.json")
    cycle = (scenario_mode or "").strip().lower() in {"all", "experiments", "suite", "*"}
    (out_dir / "arm_meta.json").write_text(
        json.dumps(
            {
                "ranking": ranking,
                "episodes": episodes,
                "steps_per_episode": steps_per_episode,
                "scenario_mode": scenario_mode,
                "scenarios": list(SCENARIOS) if cycle else [scenario_mode],
                "top_k": top_k,
                "llm_every": llm_every,
                "llm_model": llm_model,
                "seed": seed,
                "retrieval_ranking": ranking,
            },
            indent=2,
        )
    )
    return ep_rows


def _rolling(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(values)
    means = np.full(n, np.nan)
    stds = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - window + 1)
        chunk = values[lo : i + 1]
        means[i] = float(np.mean(chunk))
        stds[i] = float(np.std(chunk, ddof=0)) if len(chunk) > 1 else 0.0
    return np.arange(n), means, stds


def plot_comparison(
    results: dict[str, list[dict[str, Any]]],
    out_path: Path,
    *,
    window: int = 10,
    scenario_mode: str = "all",
) -> Path:
    """Bubble chart: reward × p95; size = retrieved z; edge weight = SLA rate."""
    from matplotlib.lines import Line2D

    _ = window
    _ = scenario_mode
    short = {
        "quality_aware": "Quality-aware",
        "similarity": "Similarity-only",
    }
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    all_z = [
        float(r["mean_retrieved_z"])
        for rows in results.values()
        for r in rows
    ]
    z_min = min(all_z) if all_z else 0.0
    z_max = max(all_z) if all_z else 1.0

    def bubble_size(z: float) -> float:
        t = (z - z_min) / max(z_max - z_min, 1e-9)
        return 40.0 + 220.0 * t

    fig, ax = plt.subplots(figsize=(7.16, 4.2), constrained_layout=True)
    for ranking, rows in results.items():
        color = RANKING_COLORS[ranking]
        xs = np.array([float(r["mean_reward"]) for r in rows])
        ys = np.array([float(r["mean_p95_ms"]) for r in rows])
        zs = np.array([float(r["mean_retrieved_z"]) for r in rows])
        sla = np.array([float(r["sla_violation_rate"]) for r in rows])
        edge_w = 0.25 + 0.75 * (sla / max(float(sla.max()), 1e-9))
        for i in range(len(xs)):
            ax.scatter(
                xs[i],
                ys[i],
                s=bubble_size(float(zs[i])),
                c=color,
                alpha=0.35,
                edgecolors=color,
                linewidths=0.6 + 1.2 * float(edge_w[i]),
                zorder=2,
            )
        mx, my, mz = float(xs.mean()), float(ys.mean()), float(zs.mean())
        ax.scatter(
            [mx],
            [my],
            s=[bubble_size(mz) * 1.35],
            c=color,
            alpha=0.95,
            edgecolors="black",
            linewidths=1.2,
            zorder=4,
        )
        ax.annotate(
            short.get(ranking, ranking),
            (mx, my),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=8,
            color=color,
            zorder=5,
        )
    ax.set_xlabel("Mean episode reward (higher better)")
    ax.set_ylabel(r"Mean $p_{95}$ latency (ms, lower better)")
    ax.set_title(
        "MEMOIR retrieval ranking ablation — bubble chart\n"
        r"(size = mean retrieved $z$; edge weight = SLA violation rate; "
        "filled = episode, outlined = mean)"
    )
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()
    z_lo, z_mid, z_hi = z_min, 0.5 * (z_min + z_max), z_max
    size_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="0.45",
            markersize=float(np.sqrt(bubble_size(z) / np.pi) * 1.15),
            label=rf"retrieved $z$≈{z:.2f}",
        )
        for z in (z_lo, z_mid, z_hi)
    ]
    arm_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=RANKING_COLORS[r],
            markersize=9,
            label=short[r],
        )
        for r in ("quality_aware", "similarity")
        if r in results
    ]
    leg1 = ax.legend(handles=arm_handles, frameon=False, loc="lower left", title="Ranking")
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, frameon=False, loc="upper left", title="Bubble size")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_path.with_suffix(".png")


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "mean_reward": round(float(np.mean([r["mean_reward"] for r in rows])), 5),
        "final_rolling_reward_10": round(
            float(np.mean([r["mean_reward"] for r in rows[-10:]])), 5
        ),
        "mean_p95_ms": round(float(np.mean([r["mean_p95_ms"] for r in rows])), 3),
        "mean_success_pct": round(float(np.mean([r["mean_success_pct"] for r in rows])), 3),
        "mean_efficiency": round(float(np.mean([r["mean_efficiency"] for r in rows])), 5),
        "mean_quality_z": round(float(np.mean([r["mean_quality_z"] for r in rows])), 5),
        "mean_retrieved_z": round(
            float(np.mean([r["mean_retrieved_z"] for r in rows])), 5
        ),
        "mean_retrieval_similarity": round(
            float(np.mean([r["mean_retrieval_similarity"] for r in rows])), 5
        ),
        "mean_sla_violation_rate": round(
            float(np.mean([r["sla_violation_rate"] for r in rows])), 5
        ),
        "mean_replica_churn": round(float(np.mean([r["replica_churn"] for r in rows])), 3),
    }


def run_retrieval_ranking_ablation(
    *,
    episodes: int = 100,
    steps: int = 40,
    llm_every: int = 10,
    top_k: int = 5,
    seed: int = 42,
    scenario: str = "all",
    llm_model: str = "qwen3:1.7b",
    out_dir: Path | None = None,
    window: int = 25,
) -> dict[str, Any]:
    root = out_dir or Path(
        "storage/logs/agents/memoir/"
        f"retrieval_ranking_{episodes}ep_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    root.mkdir(parents=True, exist_ok=True)
    rankings: list[Ranking] = ["quality_aware", "similarity"]
    results: dict[str, list[dict[str, Any]]] = {}
    t0 = time.time()
    for ranking in rankings:
        print(f"\n=== Running ranking arm: {ranking} ===", flush=True)
        results[ranking] = _run_arm(
            ranking=ranking,
            episodes=episodes,
            steps_per_episode=steps,
            llm_every=llm_every,
            top_k=top_k,
            seed=seed,
            scenario_mode=scenario,
            out_dir=root / ranking,
            llm_model=llm_model,
        )

    combined_path = root / "episode_metrics_all.csv"
    rows_all = [r for v in rankings for r in results[v]]
    with combined_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
        w.writeheader()
        w.writerows(rows_all)

    plot_path = plot_comparison(
        results, root / "retrieval_ranking_ablation", window=window, scenario_mode=scenario
    )
    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "episodes": episodes,
        "steps_per_episode": steps,
        "llm_every": llm_every,
        "top_k": top_k,
        "seed": seed,
        "scenario": scenario,
        "llm_model": llm_model,
        "held_fixed": [
            "DreamerController / world-model training",
            "LLMSupervisor prompt + model",
            f"top_k={top_k}",
            f"seed={seed}",
            f"episodes={episodes}",
            f"steps={steps}",
            f"scenario_mode={scenario}",
            "min_quality_retain / memory capacity",
        ],
        "changed": ["retrieval_ranking only (quality_aware vs similarity)"],
        "arms": {r: _summary(results[r]) for r in rankings},
        "plot": str(plot_path),
        "output_dir": str(root),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--llm-every", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario",
        default="all",
        help="Traffic regime or 'all' to cycle SCENARIOS each episode",
    )
    parser.add_argument("--llm-model", default="qwen3:1.7b")
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    run_retrieval_ranking_ablation(
        episodes=args.episodes,
        steps=args.steps,
        llm_every=args.llm_every,
        top_k=args.top_k,
        seed=args.seed,
        scenario=args.scenario,
        llm_model=args.llm_model,
        out_dir=args.out_dir,
        window=args.window,
    )


if __name__ == "__main__":
    main()
