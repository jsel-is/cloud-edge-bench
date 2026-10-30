"""Simulated ablation: full MEMOIR vs no-memory vs RL-only.

Uses the offline simulator from ``eval_runner`` (no live Chaos / GUI).
Pass ``--scenario all`` to cycle the full experiment scenario suite each episode,
or a single profile name (e.g. ``normal``) for a fixed traffic regime.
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

Variant = Literal["memoir", "no_memory", "rl_only"]

VARIANT_LABELS = {
    "memoir": "MEMOIR (full)",
    "no_memory": "MEMOIR (no memory)",
    "rl_only": "RL only",
}
VARIANT_COLORS = {
    "memoir": "#1f4e79",
    "no_memory": "#b85c38",
    "rl_only": "#2a9d8f",
}


def _resolve_scenario(scenario_mode: str, episode: int) -> str:
    """Map CLI scenario mode to the active episode scenario name."""
    key = (scenario_mode or "normal").strip().lower()
    if key in {"all", "experiments", "suite", "*"}:
        return SCENARIOS[episode % len(SCENARIOS)]
    return scenario_mode


def _run_variant(
    *,
    variant: Variant,
    episodes: int,
    steps_per_episode: int,
    llm_every: int,
    seed: int,
    scenario_mode: str,
    out_dir: Path,
    llm_model: str,
) -> list[dict[str, Any]]:
    """Run one ablation arm; return per-episode metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = MemoirConfig(
        data_dir=out_dir,
        llm_model=llm_model,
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

    use_memory = variant == "memoir"
    use_llm = variant in {"memoir", "no_memory"}

    ep_rows: list[dict[str, Any]] = []
    step_path = out_dir / "step_metrics.csv"
    ep_path = out_dir / "episode_metrics.csv"
    step_fields = [
        "episode",
        "step",
        "scenario",
        "variant",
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
        "train_loss",
        "actor_loss",
        "bar_a_match_replay",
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
            train_losses: list[float] = []
            actor_losses: list[float] = []
            bar_a_matches: list[float] = []
            viols = 0
            churn = 0
            retrieved_count = 0
            llm_called = 0

            observation0 = observation_from_state(state, scenario, ep)
            mem_emb0 = build_memory_embedding(observation0, "frontend", dim=cfg.memory_dim)
            retrieved = memory.retrieve(mem_emb0) if use_memory else []
            retrieved_count = len(retrieved)
            cognitive = build_cognitive_context(observation0, "frontend", retrieved)
            cognitive["scenario"] = scenario
            cognitive["episode"] = ep
            cognitive["ablation_variant"] = variant

            if use_llm and (ep % max(1, llm_every) == 0 or guidance.source == "default"):
                try:
                    guidance = supervisor.generate(
                        cognitive, max_replicas=int(HPA_CONFIG["max_replicas"])
                    )
                    llm_called = 1
                except Exception:  # noqa: BLE001
                    guidance = supervisor._fallback(
                        cognitive, int(HPA_CONFIG["max_replicas"])
                    )
            elif use_llm:
                guidance = supervisor.maybe_refresh(
                    cognitive,
                    max_replicas=int(HPA_CONFIG["max_replicas"]),
                    force=False,
                )
            else:
                # RL-only: fixed default strategic bounds / weights
                guidance = StrategicGuidance(
                    imin=int(HPA_CONFIG["min_replicas"]),
                    imax=int(HPA_CONFIG["max_replicas"]),
                    source="default",
                )

            guidance.imin = max(int(HPA_CONFIG["min_replicas"]), guidance.imin)
            guidance.imax = min(
                int(HPA_CONFIG["max_replicas"]), max(guidance.imax, guidance.imin)
            )

            for step in range(steps_per_episode):
                demand = _scenario_demand_profile(scenario, step, steps_per_episode, rng)
                state = simulate_environment(state, demand, rng)
                observation = observation_from_state(state, scenario, ep)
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

                # Attribute the observed outcome to the action that caused it.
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
                        bar_a_matches.append(train_stats["bar_a_match_replay"])

                m = metrics_from_state(state, replicas_before)

                if use_memory:
                    mem_emb = build_memory_embedding(
                        observation, "frontend", dim=cfg.memory_dim
                    )
                    memory.add(
                        mem_emb,
                        action_idx,
                        m["quality_z"],
                        metadata={
                            "episode": ep,
                            "scenario": scenario,
                            "reward": reward,
                            "variant": variant,
                        },
                    )

                step_w.writerow(
                    {
                        "episode": ep,
                        "step": step,
                        "scenario": scenario,
                        "variant": variant,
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
                        "retrieved_count": retrieved_count,
                        "train_loss": (
                            round(train_stats["loss"], 6) if train_stats else ""
                        ),
                        "actor_loss": (
                            round(train_stats["actor_loss"], 6) if train_stats else ""
                        ),
                        "bar_a_match_replay": (
                            round(train_stats["bar_a_match_replay"], 6)
                            if train_stats
                            else ""
                        ),
                    }
                )
                rewards.append(reward)
                p95s.append(state.p95_ms)
                succs.append(state.success_pct)
                effs.append(float(m["efficiency"]))
                zs.append(float(m["quality_z"]))
                reps.append(int(state.replicas))
                viols += int(m["sla_violation"])
                churn += int(abs(delta) > 0)

            ep_rows.append(
                {
                    "episode": ep,
                    "scenario": scenario,
                    "variant": variant,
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
                    "retrieved_count": retrieved_count,
                    "mean_train_loss": (
                        round(float(np.mean(train_losses)), 6) if train_losses else ""
                    ),
                    "mean_actor_loss": (
                        round(float(np.mean(actor_losses)), 6) if actor_losses else ""
                    ),
                    "mean_bar_a_match_replay": (
                        round(float(np.mean(bar_a_matches)), 6)
                        if bar_a_matches
                        else ""
                    ),
                }
            )
            if (ep + 1) % 20 == 0 or ep == 0:
                print(
                    f"[{variant}] episode {ep + 1}/{episodes} scenario={scenario} "
                    f"reward={ep_rows[-1]['mean_reward']:.3f} "
                    f"p95={ep_rows[-1]['mean_p95_ms']:.1f} "
                    f"success={ep_rows[-1]['mean_success_pct']:.1f}% "
                    f"guidance={guidance.source} memory={len(memory)}",
                    flush=True,
                )

    with ep_path.open("w", newline="") as ef:
        w = csv.DictWriter(ef, fieldnames=list(ep_rows[0].keys()))
        w.writeheader()
        w.writerows(ep_rows)

    controller.save(str(out_dir / "checkpoint.pt"))
    if use_memory:
        memory.save(out_dir / "memory.json")
    cycle = (scenario_mode or "").strip().lower() in {"all", "experiments", "suite", "*"}
    (out_dir / "variant_meta.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "episodes": episodes,
                "steps_per_episode": steps_per_episode,
                "scenario_mode": scenario_mode,
                "scenarios": list(SCENARIOS) if cycle else [scenario_mode],
                "use_memory": use_memory,
                "use_llm": use_llm,
                "llm_every": llm_every,
                "llm_model": llm_model,
                "seed": seed,
            },
            indent=2,
        )
    )
    return ep_rows


def _rolling(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return episode indices, rolling mean, rolling std (sample std of window)."""
    n = len(values)
    means = np.full(n, np.nan)
    stds = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - window + 1)
        chunk = values[lo : i + 1]
        means[i] = float(np.mean(chunk))
        stds[i] = float(np.std(chunk, ddof=0)) if len(chunk) > 1 else 0.0
    return np.arange(n), means, stds


def plot_ablation(
    results: dict[str, list[dict[str, Any]]],
    out_path: Path,
    *,
    window: int = 10,
    scenario_mode: str = "normal",
) -> Path:
    """Dual-axis figure: smoothed reward±std (left), smoothed latency (right)."""
    fig, ax_r = plt.subplots(figsize=(8.2, 4.6))
    ax_l = ax_r.twinx()

    for variant, rows in results.items():
        rewards = np.array([r["mean_reward"] for r in rows], dtype=float)
        latency = np.array([r["mean_p95_ms"] for r in rows], dtype=float)
        x, m_rew, s_rew = _rolling(rewards, window)
        _, m_lat, _ = _rolling(latency, window)
        color = VARIANT_COLORS[variant]
        label = VARIANT_LABELS[variant]
        ax_r.plot(x, m_rew, color=color, lw=2.2, label=label)
        ax_r.fill_between(x, m_rew - s_rew, m_rew + s_rew, color=color, alpha=0.18)
        ax_l.plot(x, m_lat, color=color, lw=1.6, ls="--", alpha=0.9)

    cycle = (scenario_mode or "").strip().lower() in {"all", "experiments", "suite", "*"}
    traffic = "experiment suite" if cycle else f"{scenario_mode} traffic"
    ax_r.set_xlabel("Episode")
    ax_r.set_ylabel("Episode mean reward (rolling ± std)")
    ax_l.set_ylabel("Episode mean $p_{95}$ latency [ms] (rolling)")
    ax_r.set_title(
        f"Ablation — {traffic} "
        f"(rolling window={window}; solid=reward, dashed=latency)"
    )
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out_path.with_suffix(".png")


def _variant_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    actor_losses = [float(r["mean_actor_loss"]) for r in rows if r["mean_actor_loss"] != ""]
    target_matches = [
        float(r["mean_bar_a_match_replay"])
        for r in rows
        if r["mean_bar_a_match_replay"] != ""
    ]
    return {
        "mean_reward": round(float(np.mean([r["mean_reward"] for r in rows])), 5),
        "final_rolling_reward_10": round(
            float(np.mean([r["mean_reward"] for r in rows[-10:]])), 5
        ),
        "mean_p95_ms": round(float(np.mean([r["mean_p95_ms"] for r in rows])), 3),
        "mean_success_pct": round(float(np.mean([r["mean_success_pct"] for r in rows])), 3),
        "mean_efficiency": round(float(np.mean([r["mean_efficiency"] for r in rows])), 5),
        "mean_quality_z": round(float(np.mean([r["mean_quality_z"] for r in rows])), 5),
        "mean_sla_violation_rate": round(
            float(np.mean([r["sla_violation_rate"] for r in rows])), 5
        ),
        "mean_replica_churn": round(float(np.mean([r["replica_churn"] for r in rows])), 3),
        "mean_actor_ce_loss": (
            round(float(np.mean(actor_losses)), 6) if actor_losses else None
        ),
        "mean_bar_a_match_replay": (
            round(float(np.mean(target_matches)), 6) if target_matches else None
        ),
    }


def run_ablation(
    *,
    episodes: int = 100,
    steps: int = 40,
    llm_every: int = 10,
    seed: int = 42,
    scenario: str = "normal",
    llm_model: str = "qwen3:1.7b",
    out_dir: Path | None = None,
    window: int = 25,
) -> dict[str, Any]:
    root = out_dir or Path(
        f"storage/logs/agents/memoir/ablation_{episodes}ep_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    root.mkdir(parents=True, exist_ok=True)
    variants: list[Variant] = ["memoir", "no_memory", "rl_only"]
    results: dict[str, list[dict[str, Any]]] = {}
    t0 = time.time()
    for variant in variants:
        print(f"\n=== Running variant: {variant} ===", flush=True)
        results[variant] = _run_variant(
            variant=variant,
            episodes=episodes,
            steps_per_episode=steps,
            llm_every=llm_every,
            seed=seed,
            scenario_mode=scenario,
            out_dir=root / variant,
            llm_model=llm_model,
        )

    # Combined episode CSV
    combined_path = root / "episode_metrics_all.csv"
    rows_all = [r for v in variants for r in results[v]]
    with combined_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
        w.writeheader()
        w.writerows(rows_all)

    # Per-scenario aggregates across variants
    by_scenario: dict[str, dict[str, Any]] = {}
    for v in variants:
        for r in results[v]:
            sc = r["scenario"]
            bucket = by_scenario.setdefault(sc, {})
            bucket.setdefault(v, []).append(r)
    scenario_summary = {
        sc: {
            v: {
                "n": len(rows),
                "mean_reward": round(float(np.mean([r["mean_reward"] for r in rows])), 5),
                "mean_p95_ms": round(float(np.mean([r["mean_p95_ms"] for r in rows])), 3),
                "mean_success_pct": round(
                    float(np.mean([r["mean_success_pct"] for r in rows])), 3
                ),
                "mean_sla_violation_rate": round(
                    float(np.mean([r["sla_violation_rate"] for r in rows])), 5
                ),
            }
            for v, rows in arms.items()
        }
        for sc, arms in by_scenario.items()
    }
    (root / "scenario_summary.json").write_text(json.dumps(scenario_summary, indent=2))

    fig_path = plot_ablation(
        results,
        root / "ablation_reward_latency",
        window=window,
        scenario_mode=scenario,
    )

    cycle = (scenario or "").strip().lower() in {"all", "experiments", "suite", "*"}
    summary = {
        "out_dir": str(root),
        "episodes": episodes,
        "steps_per_episode": steps,
        "scenario_mode": scenario,
        "scenarios": list(SCENARIOS) if cycle else [scenario],
        "llm_every": llm_every,
        "llm_model": llm_model,
        "seed": seed,
        "elapsed_seconds": round(time.time() - t0, 1),
        "figure": str(fig_path),
        "episode_metrics_csv": str(combined_path),
        "variants": {v: _variant_summary(results[v]) for v in variants},
        "by_scenario": scenario_summary,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    # convenience copies under docs/figures
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        src = fig_path.with_suffix(suffix)
        if src.exists():
            dst = fig_dir / f"memoir_ablation_memory_rl{suffix}"
            dst.write_bytes(src.read_bytes())
            summary.setdefault("figure_copies", []).append(str(dst))
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MEMOIR memory / RL ablation (simulated)")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--llm-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        help="Traffic profile, or 'all'/'experiments' to cycle the eval scenario suite",
    )
    parser.add_argument("--llm-model", type=str, default="qwen3:1.7b")
    parser.add_argument("--window", type=int, default=25, help="Rolling window for plot")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    run_ablation(
        episodes=args.episodes,
        steps=args.steps,
        llm_every=args.llm_every,
        seed=args.seed,
        scenario=args.scenario,
        llm_model=args.llm_model,
        out_dir=Path(args.out) if args.out else None,
        window=args.window,
    )


if __name__ == "__main__":
    main()
