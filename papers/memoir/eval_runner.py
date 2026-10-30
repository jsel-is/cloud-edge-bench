"""200-episode MEMOIR evaluation harness with HPA shadow comparison and LLM logging.

Episodes are simulated cloud-edge autoscaling trajectories (not live Chaos runs),
so 200 episodes complete in minutes while exercising the real MEMOIR stack:
Dreamer controller, orchestration memory, quality/reward, and Ollama LLM guidance.

HPA is *not* started in the cluster. We shadow-simulate Kubernetes HPA using the
testbed's configured target CPU (70%) and the classic desiredReplicas formula.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import DreamerController, apply_scaling_action, delta_to_action
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.llm_supervisor import LLMSupervisor
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.quality import overprovision_from_util, quality_score
from papers.memoir.reward import compute_reward
from papers.memoir.state import (
    build_cognitive_context,
    build_controller_state,
    build_memory_embedding,
)

SCENARIOS = (
    "normal",
    "flash_crowd",
    "multi_service_congestion",
    "node_failure",
    "disaster",
    "cloud_overload",
    "network_degradation",
    "edge_overload",
    "bursty_iot",
)

# Mirrors controllers/catalog.py HPA defaults used by the testbed.
HPA_CONFIG = {
    "controller": "hpa",
    "target_cpu_util_pct": 70.0,
    "min_replicas": 1,
    "max_replicas": 5,
    "decision_interval_seconds": 15,
    "cooldown_seconds": 30,
    "formula": "desired = ceil(current_replicas * (cpu_util_pct / target_cpu_util_pct))",
    "notes": "Shadow simulation only — HPA controller was not started on the cluster.",
}


@dataclass
class SimState:
    replicas: int
    demand: float  # normalized offered load in "replica-equivalents"
    cpu_pct: float
    mem_pct: float
    p95_ms: float
    success_pct: float


def _scenario_demand_profile(scenario: str, step: int, horizon: int, rng: np.random.Generator) -> float:
    """Generate offered load (replica-equivalents) for a scenario at step t."""
    t = step / max(horizon - 1, 1)
    base = {
        "normal": 1.4,
        "flash_crowd": 1.2,
        "multi_service_congestion": 2.0,
        "node_failure": 1.8,
        "disaster": 2.2,
        "cloud_overload": 2.5,
        "network_degradation": 1.6,
        "edge_overload": 2.0,
        "bursty_iot": 1.3,
    }.get(scenario, 1.5)

    if scenario == "flash_crowd":
        spike = 3.5 if 0.3 <= t <= 0.55 else 0.0
        demand = base + spike
    elif scenario == "bursty_iot":
        demand = base + (2.5 if rng.random() < 0.15 else 0.0)
    elif scenario == "disaster":
        demand = base + 1.5 * np.sin(np.pi * t) ** 2 + (1.0 if t > 0.4 else 0.0)
    elif scenario == "node_failure":
        demand = base + (1.2 if t > 0.25 else 0.0)
    elif scenario == "normal":
        demand = base + 0.3 * np.sin(2 * np.pi * t)
    else:
        demand = base + 0.8 * np.sin(2 * np.pi * t) + 0.4 * rng.random()

    return float(max(0.6, demand + 0.15 * rng.normal()))


def simulate_environment(state: SimState, demand: float, rng: np.random.Generator) -> SimState:
    """Update util / latency / success given replicas and demand."""
    r = max(1, int(state.replicas))
    load = demand / r
    cpu = float(np.clip(100.0 * load * (0.85 + 0.1 * rng.random()), 5.0, 100.0))
    mem = float(np.clip(0.65 * cpu + 10.0 * rng.random(), 5.0, 100.0))
    # Latency rises super-linearly when overloaded
    pressure = max(0.0, load - 0.9)
    p95 = float(np.clip(40.0 + 90.0 * load + 450.0 * pressure**2 + 15.0 * rng.random(), 20.0, 1200.0))
    success = float(np.clip(100.0 - 35.0 * pressure - 0.02 * max(0.0, p95 - 200.0), 70.0, 100.0))
    return SimState(replicas=r, demand=demand, cpu_pct=cpu, mem_pct=mem, p95_ms=p95, success_pct=success)


def observation_from_state(state: SimState, scenario: str, episode: int) -> dict[str, Any]:
    nodes = []
    for i in range(6):
        tier = "cloud" if i == 0 else "edge"
        jitter = 5.0 * np.sin(i + episode)
        nodes.append(
            {
                "name": f"node-{i}",
                "tier": tier,
                "cpu_pct": float(np.clip(state.cpu_pct * (0.7 + 0.1 * i / 6) + jitter, 1, 100)),
                "memory_pct": float(np.clip(state.mem_pct * (0.75 + 0.08 * i / 6), 1, 100)),
            }
        )
    return {
        "metadata": {
            "services": [
                {
                    "name": "frontend",
                    "cpu_pct": state.cpu_pct,
                    "memory_pct": state.mem_pct,
                    "running_pods": state.replicas,
                    "latency_ms": state.p95_ms,
                }
            ],
            "nodes": nodes,
            "sla": {
                "p95_latency_ms": state.p95_ms,
                "success_rate_pct": state.success_pct,
            },
            "experiment": {"id": scenario, "episode": episode},
            "current_replicas": state.replicas,
        }
    }


def hpa_desired_replicas(
    current_replicas: int,
    cpu_util_pct: float,
    *,
    target_cpu: float = 70.0,
    min_replicas: int = 1,
    max_replicas: int = 5,
) -> int:
    """Classic Kubernetes HPA compute (shadow)."""
    if cpu_util_pct <= 0:
        return current_replicas
    raw = current_replicas * (cpu_util_pct / max(target_cpu, 1e-6))
    desired = int(np.ceil(raw - 1e-9))
    # HPA tolerance band ~10%: no change if within 0.9..1.1 of target ratio
    ratio = cpu_util_pct / max(target_cpu, 1e-6)
    if 0.9 <= ratio <= 1.1:
        desired = current_replicas
    return int(np.clip(desired, min_replicas, max_replicas))


def hpa_action(current: int, desired: int) -> str:
    if desired > current:
        return "scale_up"
    if desired < current:
        return "scale_down"
    return "maintain"


def apply_delta(replicas: int, delta: int, imin: int, imax: int) -> int:
    return int(np.clip(replicas + delta, imin, imax))


def metrics_from_state(state: SimState, replicas_before: int) -> dict[str, float]:
    violation = 1.0 if state.p95_ms > 200.0 else 0.0
    if state.success_pct < 95.0:
        violation = max(violation, (100.0 - state.success_pct) / 100.0)
    overprov = overprovision_from_util(state.cpu_pct, state.mem_pct, state.replicas)
    q = quality_score(
        violation_ratio=violation if state.p95_ms > 200 else max(0.0, (state.p95_ms - 150) / 200.0) * 0.5,
        overprovision=overprov,
        delta_replicas=float(state.replicas - replicas_before),
    )
    return {
        "sla_violation": float(state.p95_ms > 200.0 or state.success_pct < 95.0),
        "p95_ms": state.p95_ms,
        "success_pct": state.success_pct,
        "overprovision": overprov,
        "quality_z": q.z,
        "s_sla": q.sla,
        "s_res": q.res,
        "s_stab": q.stab,
        "efficiency": 1.0 - overprov,
    }


def run_eval(
    *,
    episodes: int = 200,
    steps_per_episode: int = 40,
    llm_every: int = 10,
    seed: int = 42,
    out_dir: Path | None = None,
    llm_models: list[str] | None = None,
) -> dict[str, Any]:
    models = llm_models or ["qwen3:1.7b"]
    cfg = MemoirConfig(
        llm_interval_seconds=0.0,  # we trigger explicitly
        default_imax=HPA_CONFIG["max_replicas"],
        default_imin=HPA_CONFIG["min_replicas"],
        data_dir=Path("storage/logs/agents/memoir"),
        llm_model=models[0],
        llm_timeout_seconds=60.0,
    )
    cfg.ensure_dirs()
    out = out_dir or (cfg.data_dir / "eval_200ep")
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    controller = DreamerController(obs_dim=21, config=cfg)
    memory = OrchestrationMemory(cfg)
    supervisor = LLMSupervisor(cfg)
    llm_call_idx = 0

    step_path = out / "step_metrics.csv"
    ep_path = out / "episode_metrics.csv"
    reward_path = out / "reward_trends.csv"
    llm_path = out / "llm_guidance.jsonl"
    summary_path = out / "summary.json"
    hpa_cfg_path = out / "hpa_shadow_config.json"

    hpa_cfg_path.write_text(json.dumps(HPA_CONFIG, indent=2))

    step_fields = [
        "episode",
        "step",
        "scenario",
        "demand",
        "replicas",
        "memoir_action",
        "memoir_delta",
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
        "imin",
        "imax",
        "omega_lat",
        "omega_res",
        "omega_stab",
        "guidance_source",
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
        "memoir_final_replicas",
        "hpa_final_replicas_shadow",
        "guidance_source",
        "llm_called",
        "llm_model",
    ]

    step_rows: list[dict[str, Any]] = []
    ep_rows: list[dict[str, Any]] = []
    llm_records: list[dict[str, Any]] = []

    t0 = time.time()
    guidance = StrategicGuidance(imax=int(HPA_CONFIG["max_replicas"]), source="default")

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
        # Shadow HPA replica track (independent)
        hpa_replicas = 2
        controller.reset_latent()

        obs = None
        rewards: list[float] = []
        viols = 0
        p95s: list[float] = []
        succs: list[float] = []
        effs: list[float] = []
        zs: list[float] = []
        reps: list[int] = []
        churn = 0
        agree = 0
        llm_called = False
        active_model = models[0]

        # LLM guidance at episode boundaries (every llm_every episodes)
        observation0 = observation_from_state(state, scenario, ep)
        mem_emb0 = build_memory_embedding(observation0, "frontend", dim=cfg.memory_dim)
        retrieved = memory.retrieve(mem_emb0)
        cognitive = build_cognitive_context(observation0, "frontend", retrieved)
        cognitive["scenario"] = scenario
        cognitive["episode"] = ep

        if ep % llm_every == 0:
            active_model = models[llm_call_idx % len(models)]
            llm_call_idx += 1
            supervisor.config.llm_model = active_model
            cfg.llm_model = active_model
            llm_t0 = time.time()
            # Force synchronous LLM call for concrete logged results
            try:
                guidance = supervisor.generate(cognitive, max_replicas=int(HPA_CONFIG["max_replicas"]))
                llm_latency = time.time() - llm_t0
                llm_called = True
                gdict = guidance.to_dict()
                gdict["model"] = active_model
                llm_records.append(
                    {
                        "episode": ep,
                        "scenario": scenario,
                        "model": active_model,
                        "latency_seconds": round(llm_latency, 3),
                        "guidance": gdict,
                        "cognitive_summary": {
                            "anomaly_narrative": cognitive.get("anomaly_narrative"),
                            "objectives": cognitive.get("objectives"),
                            "retrieved_count": len(retrieved),
                            "service": cognitive.get("service"),
                        },
                    }
                )
            except Exception as exc:  # noqa: BLE001
                guidance = supervisor._fallback(cognitive, int(HPA_CONFIG["max_replicas"]))
                gdict = guidance.to_dict()
                gdict["model"] = active_model
                llm_records.append(
                    {
                        "episode": ep,
                        "scenario": scenario,
                        "model": active_model,
                        "error": str(exc),
                        "guidance": gdict,
                    }
                )
        else:
            # Reuse last guidance / cheap fallback refresh without blocking
            guidance = supervisor.maybe_refresh(
                cognitive, max_replicas=int(HPA_CONFIG["max_replicas"]), force=False
            )
            active_model = supervisor.config.llm_model

        guidance.imin = max(int(HPA_CONFIG["min_replicas"]), guidance.imin)
        guidance.imax = min(int(HPA_CONFIG["max_replicas"]), max(guidance.imax, guidance.imin))

        for step in range(steps_per_episode):
            demand = _scenario_demand_profile(scenario, step, steps_per_episode, rng)
            state = simulate_environment(state, demand, rng)
            observation = observation_from_state(state, scenario, ep)
            obs = build_controller_state(observation, "frontend", guidance)
            if obs.shape[0] < 21:
                obs = np.pad(obs, (0, 21 - obs.shape[0]))
            else:
                obs = obs[:21]

            # MEMOIR action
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

            # Shadow HPA on the *same observed CPU* before MEMOIR applies scaling
            hpa_des = hpa_desired_replicas(
                hpa_replicas,
                state.cpu_pct,
                target_cpu=float(HPA_CONFIG["target_cpu_util_pct"]),
                min_replicas=int(HPA_CONFIG["min_replicas"]),
                max_replicas=int(HPA_CONFIG["max_replicas"]),
            )
            hpa_act = hpa_action(hpa_replicas, hpa_des)
            hpa_replicas = hpa_des

            # Advance env with MEMOIR replica decision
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
            controller.push(
                obs,
                action_idx,
                reward,
                next_obs,
                done=step == steps_per_episode - 1,
            )
            m = metrics_from_state(state, replicas_before)

            mem_emb = build_memory_embedding(observation, "frontend", dim=cfg.memory_dim)
            memory.add(
                mem_emb,
                action_idx,
                m["quality_z"],
                metadata={"episode": ep, "scenario": scenario, "reward": reward},
            )

            match = int(
                (hpa_act == "scale_up" and delta > 0)
                or (hpa_act == "scale_down" and delta < 0)
                or (hpa_act == "maintain" and delta == 0)
            )

            row = {
                "episode": ep,
                "step": step,
                "scenario": scenario,
                "demand": round(demand, 4),
                "replicas": state.replicas,
                "memoir_action": action_name,
                "memoir_delta": delta,
                "hpa_desired": hpa_des,
                "hpa_action": hpa_act,
                "cpu_pct": round(state.cpu_pct, 2),
                "mem_pct": round(state.mem_pct, 2),
                "p95_ms": round(state.p95_ms, 2),
                "success_pct": round(state.success_pct, 2),
                "reward": round(reward, 5),
                "quality_z": round(m["quality_z"], 5),
                "s_sla": round(m["s_sla"], 5),
                "s_res": round(m["s_res"], 5),
                "s_stab": round(m["s_stab"], 5),
                "efficiency": round(m["efficiency"], 5),
                "sla_violation": int(m["sla_violation"]),
                "imin": guidance.imin,
                "imax": guidance.imax,
                "omega_lat": guidance.omega_lat,
                "omega_res": guidance.omega_res,
                "omega_stab": guidance.omega_stab,
                "guidance_source": guidance.source,
                "hpa_would_match": match,
            }
            step_rows.append(row)

            rewards.append(reward)
            viols += int(m["sla_violation"])
            p95s.append(state.p95_ms)
            succs.append(state.success_pct)
            effs.append(m["efficiency"])
            zs.append(m["quality_z"])
            reps.append(state.replicas)
            churn += abs(delta)
            agree += match
        ep_rows.append(
            {
                "episode": ep,
                "scenario": scenario,
                "steps": steps_per_episode,
                "mean_reward": round(float(np.mean(rewards)), 5),
                "total_reward": round(float(np.sum(rewards)), 5),
                "sla_violation_rate": round(viols / steps_per_episode, 5),
                "mean_p95_ms": round(float(np.mean(p95s)), 3),
                "mean_success_pct": round(float(np.mean(succs)), 3),
                "mean_efficiency": round(float(np.mean(effs)), 5),
                "mean_quality_z": round(float(np.mean(zs)), 5),
                "mean_replicas": round(float(np.mean(reps)), 3),
                "replica_churn": churn,
                "hpa_action_agreement": round(agree / steps_per_episode, 5),
                "memoir_final_replicas": state.replicas,
                "hpa_final_replicas_shadow": hpa_replicas,
                "guidance_source": guidance.source,
                "llm_called": int(llm_called),
                "llm_model": active_model,
            }
        )

        if (ep + 1) % 20 == 0:
            print(f"[memoir-eval] episode {ep + 1}/{episodes} scenario={scenario} "
                  f"mean_reward={ep_rows[-1]['mean_reward']:.3f} "
                  f"sla_viol={ep_rows[-1]['sla_violation_rate']:.2f} "
                  f"guidance={guidance.source}", flush=True)

    # Reward trends: rolling windows over episodes
    reward_trends = []
    window = 10
    means = [r["mean_reward"] for r in ep_rows]
    sla_rates = [r["sla_violation_rate"] for r in ep_rows]
    eff_means = [r["mean_efficiency"] for r in ep_rows]
    for i in range(episodes):
        lo = max(0, i - window + 1)
        reward_trends.append(
            {
                "episode": i,
                "scenario": ep_rows[i]["scenario"],
                "mean_reward": means[i],
                "rolling_mean_reward": round(float(np.mean(means[lo : i + 1])), 5),
                "sla_violation_rate": sla_rates[i],
                "rolling_sla_violation_rate": round(float(np.mean(sla_rates[lo : i + 1])), 5),
                "mean_efficiency": eff_means[i],
                "rolling_mean_efficiency": round(float(np.mean(eff_means[lo : i + 1])), 5),
            }
        )

    def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    _write_csv(step_path, step_fields, step_rows)
    _write_csv(ep_path, ep_fields, ep_rows)
    _write_csv(
        reward_path,
        [
            "episode",
            "scenario",
            "mean_reward",
            "rolling_mean_reward",
            "sla_violation_rate",
            "rolling_sla_violation_rate",
            "mean_efficiency",
            "rolling_mean_efficiency",
        ],
        reward_trends,
    )

    with llm_path.open("w") as f:
        for rec in llm_records:
            f.write(json.dumps(rec) + "\n")

    # Aggregate MEMOIR vs HPA shadow comparison
    memoir_sla = float(np.mean(sla_rates))
    # Reconstruct HPA-only SLA by replaying demands with HPA replicas only (quick pass)
    hpa_sla_rates = []
    hpa_rewards = []
    hpa_effs = []
    for ep in range(episodes):
        scenario = SCENARIOS[ep % len(SCENARIOS)]
        st = SimState(2, 1.5, 50, 40, 80, 99)
        hr = 2
        viol = 0
        rews = []
        eff = []
        ep_rng = np.random.default_rng(seed + 1000 + ep)
        for step in range(steps_per_episode):
            demand = _scenario_demand_profile(scenario, step, steps_per_episode, ep_rng)
            st = simulate_environment(st, demand, ep_rng)
            before = hr
            des = hpa_desired_replicas(hr, st.cpu_pct)
            delta = int(des - before)
            hr = des
            st.replicas = hr
            st = simulate_environment(st, demand, ep_rng)
            m = metrics_from_state(st, before)
            viol += int(st.p95_ms > 200 or st.success_pct < 95)
            obs = observation_from_state(st, scenario, ep)
            rews.append(
                compute_reward(
                    obs,
                    int(np.clip(delta, -1, 1)),
                    replicas_before=before,
                    replicas_after=hr,
                    guidance=StrategicGuidance(imax=5),
                    target_service="frontend",
                    config=cfg,
                )
            )
            eff.append(m["efficiency"])
        hpa_sla_rates.append(viol / steps_per_episode)
        hpa_rewards.append(float(np.mean(rews)))
        hpa_effs.append(float(np.mean(eff)))

    comparison = {
        "memoir": {
            "mean_episode_reward": round(float(np.mean(means)), 5),
            "mean_sla_violation_rate": round(memoir_sla, 5),
            "mean_efficiency": round(float(np.mean(eff_means)), 5),
            "mean_p95_ms": round(float(np.mean([r["mean_p95_ms"] for r in ep_rows])), 3),
            "mean_hpa_action_agreement": round(float(np.mean([r["hpa_action_agreement"] for r in ep_rows])), 5),
        },
        "hpa_shadow": {
            "config": HPA_CONFIG,
            "mean_episode_reward": round(float(np.mean(hpa_rewards)), 5),
            "mean_sla_violation_rate": round(float(np.mean(hpa_sla_rates)), 5),
            "mean_efficiency": round(float(np.mean(hpa_effs)), 5),
            "note": "HPA was not executed on the cluster; values are from shadow simulation.",
        },
        "delta_memoir_minus_hpa": {
            "mean_episode_reward": round(float(np.mean(means) - np.mean(hpa_rewards)), 5),
            "mean_sla_violation_rate": round(float(memoir_sla - np.mean(hpa_sla_rates)), 5),
            "mean_efficiency": round(float(np.mean(eff_means) - np.mean(hpa_effs)), 5),
        },
    }

    llm_sources = [r["guidance"]["source"] for r in llm_records if "guidance" in r]
    summary = {
        "episodes": episodes,
        "steps_per_episode": steps_per_episode,
        "total_steps": episodes * steps_per_episode,
        "elapsed_seconds": round(time.time() - t0, 2),
        "scenarios": list(SCENARIOS),
        "llm_calls": len(llm_records),
        "llm_successes": sum(1 for r in llm_records if r.get("guidance", {}).get("source") == "llm"),
        "llm_fallbacks": sum(1 for r in llm_records if r.get("guidance", {}).get("source") == "fallback"),
        "llm_every": llm_every,
        "llm_models": models,
        "llm_by_model": {
            m: {
                "calls": sum(1 for r in llm_records if r.get("model") == m),
                "successes": sum(
                    1
                    for r in llm_records
                    if r.get("model") == m and r.get("guidance", {}).get("source") == "llm"
                ),
                "mean_latency_s": round(
                    float(
                        np.mean(
                            [r["latency_seconds"] for r in llm_records if r.get("model") == m and "latency_seconds" in r]
                            or [0.0]
                        )
                    ),
                    3,
                ),
            }
            for m in models
        },
        "comparison": comparison,
        "artifacts": {
            "step_metrics": str(step_path),
            "episode_metrics": str(ep_path),
            "reward_trends": str(reward_path),
            "llm_guidance": str(llm_path),
            "hpa_shadow_config": str(hpa_cfg_path),
        },
        "sample_llm_guidance": llm_records[:3],
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    # Persist agent artifacts
    memory.save(cfg.data_dir / "memory.json")
    controller.save(str(cfg.data_dir / "checkpoint.pt"))

    print(json.dumps({"status": "ok", "summary": summary_path.as_posix(), **comparison}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MEMOIR multi-episode evaluation")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--llm-every", type=int, default=10, help="Call Ollama every N episodes")
    parser.add_argument(
        "--llm-models",
        type=str,
        default="qwen3:1.7b",
        help="Comma-separated Ollama models; multiple entries rotate across planning calls",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    out = Path(args.out) if args.out else None
    models = [m.strip() for m in args.llm_models.split(",") if m.strip()]
    run_eval(
        episodes=args.episodes,
        steps_per_episode=args.steps,
        llm_every=args.llm_every,
        seed=args.seed,
        out_dir=out,
        llm_models=models,
    )


if __name__ == "__main__":
    main()
