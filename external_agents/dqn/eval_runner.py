"""1000-episode Dueling DDQN evaluation on the same simulated trajectories as MEMOIR.

Reuses papers.memoir.eval_runner scenario/env/HPA-shadow helpers so results are
comparable to storage/logs/agents/memoir/eval_1000ep_*.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from external_agents.dqn.model import DuelingDDQNAgent
from external_agents.dqn.reward import reward_from_observation
from papers.memoir.eval_runner import (
    HPA_CONFIG,
    SCENARIOS,
    SimState,
    _scenario_demand_profile,
    apply_delta,
    hpa_action,
    hpa_desired_replicas,
    metrics_from_state,
    observation_from_state,
    simulate_environment,
)
from telemetry.schemas.config import load_encoder_config

ACTION_NAMES = ("scale_down", "maintain", "scale_up")
ACTION_DIM = 3


def _obs_dim() -> int:
    try:
        return int(load_encoder_config().embedding_dim)
    except Exception:  # noqa: BLE001
        return 32


def state_from_observation(observation: dict[str, Any], obs_dim: int) -> np.ndarray:
    """Build a fixed-size feature vector from simulated observation metadata."""
    meta = observation.get("metadata") or {}
    svc = (meta.get("services") or [{}])[0]
    sla = meta.get("sla") or {}
    nodes = meta.get("nodes") or []
    feats = [
        float(svc.get("cpu_pct", 0.0)) / 100.0,
        float(svc.get("memory_pct", 0.0)) / 100.0,
        float(svc.get("running_pods", 1)) / float(HPA_CONFIG["max_replicas"]),
        float(svc.get("latency_ms", 0.0)) / 1000.0,
        float(sla.get("p95_latency_ms", 0.0)) / 1000.0,
        float(sla.get("success_rate_pct", 100.0)) / 100.0,
    ]
    for node in nodes[:6]:
        feats.append(float(node.get("cpu_pct", 0.0)) / 100.0)
        feats.append(float(node.get("memory_pct", 0.0)) / 100.0)
    state = np.zeros(obs_dim, dtype=np.float32)
    n = min(obs_dim, len(feats))
    state[:n] = np.asarray(feats[:n], dtype=np.float32)
    return state


def action_to_delta(action_idx: int) -> int:
    return int(action_idx) - 1  # 0→-1, 1→0, 2→+1


def run_eval(
    *,
    episodes: int = 1000,
    steps_per_episode: int = 40,
    seed: int = 42,
    out_dir: Path | None = None,
    load_checkpoint: bool = True,
    explore: bool = True,
) -> dict[str, Any]:
    obs_dim = _obs_dim()
    out = out_dir or Path("storage/logs/agents/dueling_ddqn/eval_1000ep")
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    agent = DuelingDDQNAgent(observation_dim=obs_dim, action_dim=ACTION_DIM, device="cpu")
    ckpt = Path("storage/logs/agents/dueling_ddqn/checkpoint.pt")
    if load_checkpoint and ckpt.exists():
        try:
            agent.load(str(ckpt))
            print(f"[ddqn-eval] loaded checkpoint steps={agent.steps} epsilon={agent.epsilon:.4f}")
        except Exception as exc:  # noqa: BLE001
            print(f"[ddqn-eval] checkpoint load skipped: {exc}")

    if not explore:
        agent.epsilon = 0.0

    (out / "hpa_shadow_config.json").write_text(json.dumps(HPA_CONFIG, indent=2))

    step_fields = [
        "episode",
        "step",
        "scenario",
        "demand",
        "replicas",
        "ddqn_action",
        "ddqn_delta",
        "hpa_desired",
        "hpa_action",
        "cpu_pct",
        "mem_pct",
        "p95_ms",
        "success_pct",
        "reward",
        "quality_z",
        "s_sla",
        "s_res",
        "s_stab",
        "efficiency",
        "sla_violation",
        "epsilon",
        "hpa_would_match",
    ]
    ep_fields = [
        "episode",
        "scenario",
        "steps",
        "mean_reward",
        "total_reward",
        "sla_violation_rate",
        "mean_p95_ms",
        "mean_success_pct",
        "mean_efficiency",
        "mean_quality_z",
        "mean_replicas",
        "replica_churn",
        "hpa_action_agreement",
        "ddqn_final_replicas",
        "hpa_final_replicas_shadow",
        "epsilon",
    ]

    step_rows: list[dict[str, Any]] = []
    ep_rows: list[dict[str, Any]] = []
    t0 = time.time()
    imin = int(HPA_CONFIG["min_replicas"])
    imax = int(HPA_CONFIG["max_replicas"])

    for ep in range(episodes):
        scenario = SCENARIOS[ep % len(SCENARIOS)]
        state = SimState(
            replicas=2,
            demand=1.5,
            cpu_pct=50.0,
            mem_pct=40.0,
            p95_ms=80.0,
            success_pct=99.0,
        )
        hpa_replicas = 2
        prev_state: np.ndarray | None = None
        prev_action: int | None = None
        rewards: list[float] = []
        viols = 0
        p95s: list[float] = []
        succs: list[float] = []
        effs: list[float] = []
        zs: list[float] = []
        reps: list[int] = []
        churn = 0
        agree = 0

        for step in range(steps_per_episode):
            demand = _scenario_demand_profile(scenario, step, steps_per_episode, rng)
            state = simulate_environment(state, demand, rng)
            observation = observation_from_state(state, scenario, ep)
            # Align node fields with DDQN reward expectations
            for node in observation["metadata"]["nodes"]:
                node["cpu_capacity"] = 100.0
                node["cpu_used"] = float(node.get("cpu_pct", 0.0))
                node["mem_capacity"] = 100.0
                node["mem_used"] = float(node.get("memory_pct", 0.0))

            obs_vec = state_from_observation(observation, obs_dim)

            if prev_state is not None and prev_action is not None:
                r_train = reward_from_observation(observation, prev_action)
                agent.remember(prev_state, prev_action, r_train, obs_vec, done=False)
                agent.replay()
                if agent.steps % 10 == 0:
                    agent.train_step()

            action_idx = agent.act(obs_vec)
            delta = action_to_delta(action_idx)
            replicas_before = state.replicas
            new_replicas = apply_delta(replicas_before, delta, imin, imax)
            delta = int(new_replicas - replicas_before)
            action_idx = delta + 1
            action_name = ACTION_NAMES[action_idx]

            hpa_des = hpa_desired_replicas(
                hpa_replicas,
                state.cpu_pct,
                target_cpu=float(HPA_CONFIG["target_cpu_util_pct"]),
                min_replicas=imin,
                max_replicas=imax,
            )
            hpa_act = hpa_action(hpa_replicas, hpa_des)
            hpa_replicas = hpa_des

            # Reward for logging uses post-decision observation after applying scale
            state.replicas = new_replicas
            state = simulate_environment(state, demand, rng)
            post_obs = observation_from_state(state, scenario, ep)
            for node in post_obs["metadata"]["nodes"]:
                node["cpu_capacity"] = 100.0
                node["cpu_used"] = float(node.get("cpu_pct", 0.0))
                node["mem_capacity"] = 100.0
                node["mem_used"] = float(node.get("memory_pct", 0.0))
            reward = reward_from_observation(post_obs, action_idx)
            m = metrics_from_state(state, replicas_before)

            match = int(
                (hpa_act == "scale_up" and delta > 0)
                or (hpa_act == "scale_down" and delta < 0)
                or (hpa_act == "maintain" and delta == 0)
            )

            agent.steps += 1
            prev_state = obs_vec
            prev_action = action_idx

            rewards.append(reward)
            viols += int(m["sla_violation"])
            p95s.append(m["p95_ms"])
            succs.append(m["success_pct"])
            effs.append(m["efficiency"])
            zs.append(m["quality_z"])
            reps.append(state.replicas)
            churn += int(delta != 0)
            agree += match

            step_rows.append(
                {
                    "episode": ep,
                    "step": step,
                    "scenario": scenario,
                    "demand": round(demand, 4),
                    "replicas": state.replicas,
                    "ddqn_action": action_name,
                    "ddqn_delta": delta,
                    "hpa_desired": hpa_des,
                    "hpa_action": hpa_act,
                    "cpu_pct": round(state.cpu_pct, 3),
                    "mem_pct": round(state.mem_pct, 3),
                    "p95_ms": round(state.p95_ms, 3),
                    "success_pct": round(state.success_pct, 3),
                    "reward": round(reward, 5),
                    "quality_z": round(m["quality_z"], 5),
                    "s_sla": round(m["s_sla"], 5),
                    "s_res": round(m["s_res"], 5),
                    "s_stab": round(m["s_stab"], 5),
                    "efficiency": round(m["efficiency"], 5),
                    "sla_violation": m["sla_violation"],
                    "epsilon": round(agent.epsilon, 5),
                    "hpa_would_match": match,
                }
            )

        ep_rows.append(
            {
                "episode": ep,
                "scenario": scenario,
                "steps": steps_per_episode,
                "mean_reward": float(np.mean(rewards)),
                "total_reward": float(np.sum(rewards)),
                "sla_violation_rate": viols / steps_per_episode,
                "mean_p95_ms": float(np.mean(p95s)),
                "mean_success_pct": float(np.mean(succs)),
                "mean_efficiency": float(np.mean(effs)),
                "mean_quality_z": float(np.mean(zs)),
                "mean_replicas": float(np.mean(reps)),
                "replica_churn": churn,
                "hpa_action_agreement": agree / steps_per_episode,
                "ddqn_final_replicas": state.replicas,
                "hpa_final_replicas_shadow": hpa_replicas,
                "epsilon": round(agent.epsilon, 5),
            }
        )

        if (ep + 1) % 20 == 0 or ep == 0:
            print(
                f"[ddqn-eval] episode {ep + 1}/{episodes} scenario={scenario} "
                f"mean_reward={float(np.mean(rewards)):.3f} "
                f"sla_viol={viols / steps_per_episode:.2f} epsilon={agent.epsilon:.3f}"
            )

    # Reward trends
    window = max(10, episodes // 20)
    reward_rows = []
    means = [r["mean_reward"] for r in ep_rows]
    for i in range(episodes):
        lo = max(0, i - window + 1)
        roll = float(np.mean(means[lo : i + 1]))
        reward_rows.append(
            {
                "episode": i,
                "mean_reward": means[i],
                "rolling_mean_reward": roll,
                "scenario": ep_rows[i]["scenario"],
            }
        )

    step_path = out / "step_metrics.csv"
    ep_path = out / "episode_metrics.csv"
    reward_path = out / "reward_trends.csv"
    summary_path = out / "summary.json"

    with step_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=step_fields)
        w.writeheader()
        w.writerows(step_rows)
    with ep_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ep_fields)
        w.writeheader()
        w.writerows(ep_rows)
    with reward_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "mean_reward", "rolling_mean_reward", "scenario"])
        w.writeheader()
        w.writerows(reward_rows)

    memoir_like = {
        "mean_episode_reward": float(np.mean(means)),
        "mean_sla_violation_rate": float(np.mean([r["sla_violation_rate"] for r in ep_rows])),
        "mean_efficiency": float(np.mean([r["mean_efficiency"] for r in ep_rows])),
        "mean_p95_ms": float(np.mean([r["mean_p95_ms"] for r in ep_rows])),
        "mean_hpa_action_agreement": float(np.mean([r["hpa_action_agreement"] for r in ep_rows])),
    }

    # Rough HPA shadow reward proxy: use quality metrics only (no DDQN reward)
    # Already tracked per-step via quality; approximate from episode efficiency/SLA
    hpa_shadow = {
        "config": HPA_CONFIG,
        "mean_hpa_action_agreement": memoir_like["mean_hpa_action_agreement"],
        "note": "HPA was not executed on the cluster; agreement is vs shadow desired-replicas only.",
    }

    elapsed = time.time() - t0
    summary = {
        "controller": "dueling_ddqn",
        "episodes": episodes,
        "steps_per_episode": steps_per_episode,
        "total_steps": episodes * steps_per_episode,
        "seed": seed,
        "obs_dim": obs_dim,
        "action_dim": ACTION_DIM,
        "elapsed_seconds": round(elapsed, 2),
        "final_epsilon": round(agent.epsilon, 5),
        "final_agent_steps": agent.steps,
        "dueling_ddqn": memoir_like,
        "hpa_shadow": hpa_shadow,
        "artifacts": {
            "step_metrics": str(step_path),
            "episode_metrics": str(ep_path),
            "reward_trends": str(reward_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    # Persist trained weights from this eval
    agent.save(str(out / "checkpoint_after_eval.pt"))
    print(json.dumps({"status": "ok", "summary": summary_path.as_posix(), **memoir_like}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dueling DDQN multi-episode evaluation")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--greedy", action="store_true", help="Disable exploration (epsilon=0)")
    args = parser.parse_args()
    run_eval(
        episodes=args.episodes,
        steps_per_episode=args.steps,
        seed=args.seed,
        out_dir=Path(args.out) if args.out else None,
        load_checkpoint=not args.no_checkpoint,
        explore=not args.greedy,
    )


if __name__ == "__main__":
    main()
