"""Produce paper metrics from MEMOIR evaluation artifacts.

Computes orchestration efficiency, SLA/QoS, learning, scaling stability,
adaptation speed, Dreamer prediction quality (secondary), memory quality,
LLM contribution, and overhead from eval_1000ep logs + checkpoint/memory.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import ACTION_DIM, DreamerController
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.state import build_controller_state, build_memory_embedding


def _f(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = row.get(key, default)
        return float(v) if v not in ("", None) else default
    except (TypeError, ValueError):
        return default


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def _obs_from_step(row: dict[str, str]) -> dict[str, Any]:
    cpu = _f(row, "cpu_pct")
    mem = _f(row, "mem_pct")
    reps = max(1, int(_f(row, "replicas", 1)))
    p95 = _f(row, "p95_ms")
    success = _f(row, "success_pct", 100.0)
    nodes = [{"cpu_pct": cpu * (0.7 + 0.05 * i), "memory_pct": mem * (0.75 + 0.04 * i)} for i in range(6)]
    return {
        "metadata": {
            "services": [
                {
                    "name": "frontend",
                    "cpu_pct": cpu,
                    "memory_pct": mem,
                    "running_pods": reps,
                    "latency_ms": p95,
                }
            ],
            "nodes": nodes,
            "sla": {"p95_latency_ms": p95, "success_rate_pct": success},
            "current_replicas": reps,
        }
    }


def _guidance_from_step(row: dict[str, str]) -> StrategicGuidance:
    return StrategicGuidance(
        imin=max(1, int(_f(row, "imin", 1))),
        imax=max(1, int(_f(row, "imax", 5))),
        omega_lat=_f(row, "omega_lat", 0.45),
        omega_res=_f(row, "omega_res", 0.35),
        omega_stab=_f(row, "omega_stab", 0.2),
        source=str(row.get("guidance_source") or "default"),
    )


def _state_vec(row: dict[str, str]) -> np.ndarray:
    g = _guidance_from_step(row)
    obs = _obs_from_step(row)
    st = build_controller_state(obs, "frontend", g)
    if st.shape[0] < 21:
        st = np.pad(st, (0, 21 - st.shape[0]))
    return st[:21].astype(np.float32)


def compute_orchestration_efficiency(steps: list[dict[str, str]], episodes: list[dict[str, str]]) -> dict[str, Any]:
    cpu_per_rep = [_f(r, "cpu_pct") / max(_f(r, "replicas", 1), 1) for r in steps]
    mem_per_rep = [_f(r, "mem_pct") / max(_f(r, "replicas", 1), 1) for r in steps]
    # Normalize util-per-replica by 100 so values are in [0,1]-ish
    norm_cpu = [min(1.0, x / 100.0) for x in cpu_per_rep]
    norm_mem = [min(1.0, x / 100.0) for x in mem_per_rep]
    avg_replicas = float(np.mean([_f(r, "replicas") for r in steps]))
    overprov = [1.0 - _f(r, "efficiency") for r in steps]
    hpa_final = [_f(r, "hpa_final_replicas_shadow") for r in episodes]
    memoir_final = [_f(r, "memoir_final_replicas") for r in episodes]
    memoir_mean_rep = [_f(r, "mean_replicas") for r in episodes]
    # Resource savings vs HPA: positive => MEMOIR used fewer replicas on average at episode end
    replica_savings_vs_hpa = float(np.mean([(h - m) / max(h, 1) for h, m in zip(hpa_final, memoir_final)]))
    return {
        "normalized_cpu_util_per_active_replica": round(float(np.mean(norm_cpu)), 5),
        "normalized_memory_util_per_active_replica": round(float(np.mean(norm_mem)), 5),
        "average_replica_count": round(avg_replicas, 4),
        "mean_overprovisioning_ratio": round(float(np.mean(overprov)), 5),
        "mean_efficiency_score": round(float(np.mean([_f(r, "efficiency") for r in steps])), 5),
        "resource_savings_vs_hpa_shadow_replica_fraction": round(replica_savings_vs_hpa, 5),
        "mean_replicas_memoir_episode": round(float(np.mean(memoir_mean_rep)), 4),
        "mean_final_replicas_hpa_shadow": round(float(np.mean(hpa_final)), 4),
        "mean_final_replicas_memoir": round(float(np.mean(memoir_final)), 4),
        "note": "Savings vs HPA are shadow-sim comparisons (HPA not executed on cluster).",
    }


def compute_sla_qos(steps: list[dict[str, str]], episodes: list[dict[str, str]]) -> dict[str, Any]:
    viol = [_f(r, "sla_violation") for r in steps]
    success = [_f(r, "success_pct") for r in steps]
    p95 = [_f(r, "p95_ms") for r in steps]
    dropped = [max(0.0, 100.0 - s) / 100.0 for s in success]
    # Under increasing workload: bin by demand terciles
    demands = np.array([_f(r, "demand") for r in steps])
    q1, q2 = np.quantile(demands, [1 / 3, 2 / 3])
    bins = {
        "low_demand": demands <= q1,
        "mid_demand": (demands > q1) & (demands <= q2),
        "high_demand": demands > q2,
    }
    by_load = {}
    for name, mask in bins.items():
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        by_load[name] = {
            "n_steps": int(len(idx)),
            "sla_violation_rate": round(float(np.mean([viol[i] for i in idx])), 5),
            "mean_success_rate_pct": round(float(np.mean([success[i] for i in idx])), 3),
            "mean_p95_ms": round(float(np.mean([p95[i] for i in idx])), 3),
            "mean_dropped_request_fraction": round(float(np.mean([dropped[i] for i in idx])), 5),
        }
    return {
        "sla_violation_rate": round(float(np.mean(viol)), 5),
        "mean_request_success_rate_pct": round(float(np.mean(success)), 3),
        "mean_p95_latency_ms": round(float(np.mean(p95)), 3),
        "p95_latency_p50_ms": round(float(np.median(p95)), 3),
        "p95_latency_p95_ms": round(float(np.quantile(p95, 0.95)), 3),
        "mean_dropped_request_fraction": round(float(np.mean(dropped)), 5),
        "by_demand_regime": by_load,
        "episode_mean_sla_violation_rate": round(
            float(np.mean([_f(r, "sla_violation_rate") for r in episodes])), 5
        ),
    }


def compute_learning(episodes: list[dict[str, str]], trends: list[dict[str, str]]) -> dict[str, Any]:
    rewards = np.array([_f(r, "mean_reward") for r in episodes])
    totals = np.array([_f(r, "total_reward") for r in episodes])
    roll = np.array([_f(r, "rolling_mean_reward") for r in trends])
    x = np.arange(len(rewards))
    slope = float(np.polyfit(x, roll, 1)[0]) if len(roll) > 1 else 0.0
    # Convergence speed: first episode where rolling mean stays within 5% of final 100-ep mean for 50 eps
    final_ref = float(np.mean(rewards[-100:])) if len(rewards) >= 100 else float(np.mean(rewards))
    band = 0.05 * max(abs(final_ref), 1e-3)
    converge_ep = None
    for i in range(len(roll) - 50):
        window = roll[i : i + 50]
        if np.all(np.abs(window - final_ref) <= band):
            converge_ep = int(i)
            break
    # Stability after workload shifts: variance of reward in first 10 steps... use episode reward delta across scenario changes
    scenarios = [r["scenario"] for r in episodes]
    shift_vars = []
    for i in range(1, len(episodes)):
        if scenarios[i] != scenarios[i - 1]:
            # local variance around shift (±5 episodes)
            lo, hi = max(0, i - 2), min(len(rewards), i + 8)
            shift_vars.append(float(np.var(rewards[lo:hi])))
    blocks = {}
    for a, b, name in [(0, 250, "ep_0_249"), (250, 500, "ep_250_499"), (500, 750, "ep_500_749"), (750, 1000, "ep_750_999")]:
        if len(rewards) >= b:
            blocks[name] = {
                "mean_reward": round(float(np.mean(rewards[a:b])), 5),
                "reward_variance": round(float(np.var(rewards[a:b])), 5),
                "mean_cumulative_reward": round(float(np.mean(totals[a:b])), 5),
            }
    return {
        "mean_episode_reward": round(float(np.mean(rewards)), 5),
        "mean_cumulative_reward_per_episode": round(float(np.mean(totals)), 5),
        "reward_variance": round(float(np.var(rewards)), 5),
        "reward_std": round(float(np.std(rewards)), 5),
        "rolling_mean_slope_per_episode": round(slope, 8),
        "convergence_episode_estimate": converge_ep,
        "converged": converge_ep is not None,
        "final_100ep_mean_reward": round(final_ref, 5),
        "reward_variance_after_scenario_shifts": round(float(np.mean(shift_vars)), 5) if shift_vars else None,
        "blocks": blocks,
    }


def compute_scaling_stability(steps: list[dict[str, str]]) -> dict[str, Any]:
    deltas = np.array([_f(r, "memoir_delta") for r in steps])
    actions = [r.get("memoir_action", "maintain") for r in steps]
    n = len(steps)
    n_scale = int(np.sum(deltas != 0))
    # Oscillation: sign flips of nonzero deltas
    nonzero = deltas[deltas != 0]
    flips = 0
    for i in range(1, len(nonzero)):
        if nonzero[i] * nonzero[i - 1] < 0:
            flips += 1
    osc_rate = flips / max(len(nonzero) - 1, 1)
    abs_di = np.abs(deltas)
    # Stable region: maintain + no SLA violation + efficiency > 0.4
    stable = 0
    for r in steps:
        if r.get("memoir_action") == "maintain" and _f(r, "sla_violation") == 0 and _f(r, "efficiency") >= 0.4:
            stable += 1
    return {
        "num_scaling_actions": n_scale,
        "scaling_action_rate": round(n_scale / max(n, 1), 5),
        "action_mix": {
            "scale_up": actions.count("scale_up"),
            "scale_down": actions.count("scale_down"),
            "maintain": actions.count("maintain"),
        },
        "mean_abs_delta_replicas": round(float(np.mean(abs_di)), 5),
        "mean_abs_delta_when_scaling": round(float(np.mean(abs_di[deltas != 0])), 5) if n_scale else 0.0,
        "replica_oscillation_rate": round(float(osc_rate), 5),
        "fraction_steps_in_stable_operating_region": round(stable / max(n, 1), 5),
        "definition_stable_region": "maintain AND no SLA violation AND efficiency>=0.4",
    }


def compute_adaptation_speed(steps: list[dict[str, str]]) -> dict[str, Any]:
    """Steps after episode start (regime change) until SLA healthy for 3 consecutive steps."""
    by_ep: dict[int, list[dict[str, str]]] = defaultdict(list)
    for r in steps:
        by_ep[int(_f(r, "episode"))].append(r)
    recoveries = []
    never = 0
    for ep, rows in by_ep.items():
        rows = sorted(rows, key=lambda x: int(_f(x, "step")))
        # Only count stressful starts (first step already violating or high demand)
        if not rows:
            continue
        stressful = _f(rows[0], "sla_violation") == 1 or _f(rows[0], "demand") >= 2.0
        if not stressful:
            continue
        recovered_at = None
        streak = 0
        for r in rows:
            ok = _f(r, "sla_violation") == 0 and _f(r, "p95_ms") <= 200
            streak = streak + 1 if ok else 0
            if streak >= 3:
                recovered_at = int(_f(r, "step")) + 1  # control intervals
                break
        if recovered_at is None:
            never += 1
        else:
            recoveries.append(recovered_at)
    return {
        "stressful_regime_starts": len(recoveries) + never,
        "mean_control_intervals_to_recover": round(float(np.mean(recoveries)), 3) if recoveries else None,
        "median_control_intervals_to_recover": round(float(np.median(recoveries)), 3) if recoveries else None,
        "recovery_success_rate": round(len(recoveries) / max(len(recoveries) + never, 1), 5),
        "never_recovered_within_episode": never,
        "definition": "After stressful episode start, intervals until 3 consecutive non-violating steps (p95<=200).",
    }


def compute_dreamer_quality(steps: list[dict[str, str]], ckpt: Path) -> dict[str, Any]:
    cfg = MemoirConfig(device="cpu")
    ctrl = DreamerController(obs_dim=21, config=cfg)
    if not ckpt.exists():
        return {"available": False, "reason": "checkpoint missing"}
    try:
        ctrl.load(str(ckpt))
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": str(exc)}

    # Sample consecutive step pairs within episodes
    pairs = []
    for i in range(len(steps) - 1):
        a, b = steps[i], steps[i + 1]
        if int(_f(a, "episode")) != int(_f(b, "episode")):
            continue
        if int(_f(b, "step")) != int(_f(a, "step")) + 1:
            continue
        pairs.append((a, b))
        if len(pairs) >= 2000:
            break
    if len(pairs) < 32:
        return {"available": False, "reason": "too few consecutive pairs"}

    rng = np.random.default_rng(0)
    idx = rng.choice(len(pairs), size=min(512, len(pairs)), replace=False)
    rew_errs = []
    state_errs = []
    device = ctrl.device
    with torch.no_grad():
        for j in idx:
            cur, nxt = pairs[int(j)]
            o = torch.as_tensor(_state_vec(cur), device=device).view(1, -1)
            on = torch.as_tensor(_state_vec(nxt), device=device).view(1, -1)
            delta = int(_f(cur, "memoir_delta"))
            a_idx = int(np.clip(delta + 1, 0, 2))
            a = torch.zeros(1, ACTION_DIM, device=device)
            a[0, a_idx] = 1.0
            h0 = torch.zeros(1, cfg.latent_dim, device=device)
            a0 = torch.zeros(1, ACTION_DIM, device=device)
            h = ctrl.repr(o, h0, a0)
            h_prior = ctrl.transition(h, a)
            h_post = ctrl.repr(on, h, a)
            r_pred = float(ctrl.reward_model(h_post).item())
            r_true = _f(nxt, "reward")
            rew_errs.append((r_pred - r_true) ** 2)
            state_errs.append(float(torch.mean((h_prior - h_post) ** 2).item()))

    return {
        "available": True,
        "n_eval_transitions": int(len(idx)),
        "latent_reward_prediction_mse": round(float(np.mean(rew_errs)), 6),
        "latent_reward_prediction_rmse": round(float(np.sqrt(np.mean(rew_errs))), 6),
        "short_horizon_latent_state_prediction_mse": round(float(np.mean(state_errs)), 6),
        "note": "Secondary metric; reconstructed observations from logged step features.",
    }


def compute_memory_quality(memory_path: Path, steps: list[dict[str, str]]) -> dict[str, Any]:
    cfg = MemoirConfig(memory_dim=32, top_k=5, min_quality_retain=0.0)
    mem = OrchestrationMemory(cfg)
    if memory_path.exists():
        mem.load(memory_path)
    if len(mem) == 0:
        return {"available": False, "reason": "empty memory"}

    qualities = np.array([it.quality for it in mem.items])
    successful = qualities >= 0.5
    # Probe retrieval on a sample of step embeddings
    sims = []
    retrieved_z = []
    success_fracs = []
    rng = np.random.default_rng(1)
    sample_idx = rng.choice(len(steps), size=min(300, len(steps)), replace=False)
    t_faiss = []
    for j in sample_idx:
        row = steps[int(j)]
        emb = build_memory_embedding(_obs_from_step(row), "frontend", dim=cfg.memory_dim)
        t0 = time.perf_counter()
        hits = mem.retrieve(emb, top_k=5)
        t_faiss.append((time.perf_counter() - t0) * 1000.0)
        if not hits:
            continue
        q = emb / (np.linalg.norm(emb) + 1e-8)
        for it in hits:
            v = np.asarray(it.state, dtype=np.float32)
            sims.append(float(np.dot(q, v)))
            retrieved_z.append(it.quality)
        success_fracs.append(float(np.mean([1.0 if it.quality >= 0.5 else 0.0 for it in hits])))

    return {
        "available": True,
        "memory_size": len(mem),
        "mean_stored_z_t": round(float(np.mean(qualities)), 5),
        "fraction_stored_successful_outcomes_z_ge_0_5": round(float(np.mean(successful)), 5),
        "mean_retrieved_z_t": round(float(np.mean(retrieved_z)), 5) if retrieved_z else None,
        "mean_cosine_similarity_topk_to_query": round(float(np.mean(sims)), 5) if sims else None,
        "fraction_retrieved_successful_outcomes": round(float(np.mean(success_fracs)), 5) if success_fracs else None,
        "faiss_retrieval_latency_ms_mean": round(float(np.mean(t_faiss)), 4) if t_faiss else None,
        "faiss_retrieval_latency_ms_p95": round(float(np.quantile(t_faiss, 0.95)), 4) if t_faiss else None,
        "backend": "faiss.IndexFlatIP",
    }


def compute_llm_contribution(
    steps: list[dict[str, str]],
    episodes: list[dict[str, str]],
    llm_records: list[dict[str, Any]],
) -> dict[str, Any]:
    # Episodes where an LLM call happened vs not
    called = [r for r in episodes if str(r.get("llm_called")) in ("1", "True", "true")]
    not_called = [r for r in episodes if str(r.get("llm_called")) not in ("1", "True", "true")]

    def agg(rows: list[dict[str, str]]) -> dict[str, float]:
        if not rows:
            return {}
        return {
            "n": len(rows),
            "mean_sla_violation_rate": round(float(np.mean([_f(r, "sla_violation_rate") for r in rows])), 5),
            "mean_efficiency": round(float(np.mean([_f(r, "mean_efficiency") for r in rows])), 5),
            "mean_reward": round(float(np.mean([_f(r, "mean_reward") for r in rows])), 5),
            "mean_replicas": round(float(np.mean([_f(r, "mean_replicas") for r in rows])), 4),
        }

    # Guidance update frequency
    n_eps = len(episodes)
    n_llm = len(llm_records)
    # How often bounds/priorities change between consecutive LLM outputs
    bound_changes = 0
    priority_changes = 0
    for i in range(1, len(llm_records)):
        g0 = llm_records[i - 1].get("guidance") or {}
        g1 = llm_records[i].get("guidance") or {}
        if (g0.get("imin"), g0.get("imax")) != (g1.get("imin"), g1.get("imax")):
            bound_changes += 1
        w0 = (round(float(g0.get("omega_lat", 0)), 3), round(float(g0.get("omega_res", 0)), 3), round(float(g0.get("omega_stab", 0)), 3))
        w1 = (round(float(g1.get("omega_lat", 0)), 3), round(float(g1.get("omega_res", 0)), 3), round(float(g1.get("omega_stab", 0)), 3))
        if w0 != w1:
            priority_changes += 1

    # Compare steps under llm vs fallback guidance_source
    llm_steps = [r for r in steps if r.get("guidance_source") == "llm"]
    fb_steps = [r for r in steps if r.get("guidance_source") == "fallback"]

    def step_agg(rows: list[dict[str, str]]) -> dict[str, float]:
        if not rows:
            return {}
        return {
            "n_steps": len(rows),
            "sla_violation_rate": round(float(np.mean([_f(r, "sla_violation") for r in rows])), 5),
            "mean_efficiency": round(float(np.mean([_f(r, "efficiency") for r in rows])), 5),
            "mean_p95_ms": round(float(np.mean([_f(r, "p95_ms") for r in rows])), 3),
            "mean_replicas": round(float(np.mean([_f(r, "replicas") for r in rows])), 4),
        }

    llm_step = step_agg(llm_steps)
    fb_step = step_agg(fb_steps)
    delta = {}
    if llm_step and fb_step:
        delta = {
            "sla_violation_rate_llm_minus_fallback": round(
                llm_step["sla_violation_rate"] - fb_step["sla_violation_rate"], 5
            ),
            "efficiency_llm_minus_fallback": round(llm_step["mean_efficiency"] - fb_step["mean_efficiency"], 5),
            "p95_ms_llm_minus_fallback": round(llm_step["mean_p95_ms"] - fb_step["mean_p95_ms"], 3),
        }

    by_model: dict[str, Any] = defaultdict(list)
    for rec in llm_records:
        by_model[str(rec.get("model") or "unknown")].append(rec.get("latency_seconds", 0))

    return {
        "guidance_update_count": n_llm,
        "guidance_update_frequency_per_episode": round(n_llm / max(n_eps, 1), 5),
        "fraction_llm_calls_changing_scaling_bounds": round(bound_changes / max(n_llm - 1, 1), 5),
        "fraction_llm_calls_changing_priorities": round(priority_changes / max(n_llm - 1, 1), 5),
        "episodes_with_llm_call": agg(called),
        "episodes_without_llm_call": agg(not_called),
        "steps_under_llm_guidance": llm_step,
        "steps_under_fallback_guidance": fb_step,
        "improvement_llm_vs_fallback": delta,
        "llm_latency_seconds_by_model": {
            m: {
                "calls": len(v),
                "mean": round(float(np.mean(v)), 3),
                "p95": round(float(np.quantile(v, 0.95)), 3),
            }
            for m, v in by_model.items()
        },
    }


def compute_overhead(
    steps: list[dict[str, str]],
    llm_records: list[dict[str, Any]],
    memory_path: Path,
    ckpt: Path,
) -> dict[str, Any]:
    cfg = MemoirConfig(device="cpu", memory_dim=32)
    ctrl = DreamerController(obs_dim=21, config=cfg)
    if ckpt.exists():
        try:
            ctrl.load(str(ckpt))
        except Exception:  # noqa: BLE001
            pass
    mem = OrchestrationMemory(cfg)
    if memory_path.exists():
        mem.load(memory_path)

    # Microbenchmark Dreamer act + FAISS on sample states
    sample = steps[:: max(1, len(steps) // 200)][:200]
    dreamer_ms = []
    faiss_ms = []
    total_ms = []
    for row in sample:
        st = _state_vec(row)
        emb = build_memory_embedding(_obs_from_step(row), "frontend", dim=32)
        t0 = time.perf_counter()
        _ = mem.retrieve(emb, top_k=5)
        t1 = time.perf_counter()
        _ = ctrl.act(st, explore=False)
        t2 = time.perf_counter()
        faiss_ms.append((t1 - t0) * 1000)
        dreamer_ms.append((t2 - t1) * 1000)
        total_ms.append((t2 - t0) * 1000)

    llm_lat = [float(r.get("latency_seconds", 0)) * 1000 for r in llm_records if "latency_seconds" in r]
    return {
        "dreamer_inference_ms_mean": round(float(np.mean(dreamer_ms)), 4),
        "dreamer_inference_ms_p95": round(float(np.quantile(dreamer_ms, 0.95)), 4),
        "faiss_retrieval_ms_mean": round(float(np.mean(faiss_ms)), 4),
        "faiss_retrieval_ms_p95": round(float(np.quantile(faiss_ms, 0.95)), 4),
        "short_horizon_decision_ms_mean_faiss_plus_dreamer": round(float(np.mean(total_ms)), 4),
        "llm_inference_ms_mean": round(float(np.mean(llm_lat)), 2) if llm_lat else None,
        "llm_inference_ms_p95": round(float(np.quantile(llm_lat, 0.95)), 2) if llm_lat else None,
        "note": "LLM runs on long-horizon timer, not every control interval.",
        "n_microbench_samples": len(sample),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# MEMOIR Evaluation Metrics Report",
        "",
        f"Source: `{report['source']}`",
        f"Episodes: **{report['episodes']}**, steps: **{report['total_steps']}**",
        "",
        "## 1. Orchestration efficiency",
        "```json",
        json.dumps(report["orchestration_efficiency"], indent=2),
        "```",
        "",
        "## 2. SLA / QoS performance",
        "```json",
        json.dumps(report["sla_qos"], indent=2),
        "```",
        "",
        "## 3. Learning performance",
        "```json",
        json.dumps(report["learning_performance"], indent=2),
        "```",
        "",
        "## 4. Scaling stability",
        "```json",
        json.dumps(report["scaling_stability"], indent=2),
        "```",
        "",
        "## 5. Adaptation speed",
        "```json",
        json.dumps(report["adaptation_speed"], indent=2),
        "```",
        "",
        "## 6. Dreamer prediction / model quality (secondary)",
        "```json",
        json.dumps(report["dreamer_model_quality"], indent=2),
        "```",
        "",
        "## 7. Memory quality",
        "```json",
        json.dumps(report["memory_quality"], indent=2),
        "```",
        "",
        "## 8. LLM contribution",
        "```json",
        json.dumps(report["llm_contribution"], indent=2),
        "```",
        "",
        "## 9. Overhead",
        "```json",
        json.dumps(report["overhead"], indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    root = Path("storage/logs/agents/memoir/eval_1000ep")
    steps = _load_csv(root / "step_metrics.csv")
    episodes = _load_csv(root / "episode_metrics.csv")
    trends = _load_csv(root / "reward_trends.csv")
    llm_records = [json.loads(l) for l in (root / "llm_guidance.jsonl").read_text().splitlines() if l.strip()]
    ckpt = Path("storage/logs/agents/memoir/checkpoint.pt")
    memory_path = Path("storage/logs/agents/memoir/memory.json")

    report = {
        "source": str(root),
        "episodes": len(episodes),
        "total_steps": len(steps),
        "orchestration_efficiency": compute_orchestration_efficiency(steps, episodes),
        "sla_qos": compute_sla_qos(steps, episodes),
        "learning_performance": compute_learning(episodes, trends),
        "scaling_stability": compute_scaling_stability(steps),
        "adaptation_speed": compute_adaptation_speed(steps),
        "dreamer_model_quality": compute_dreamer_quality(steps, ckpt),
        "memory_quality": compute_memory_quality(memory_path, steps),
        "llm_contribution": compute_llm_contribution(steps, episodes, llm_records),
        "overhead": compute_overhead(steps, llm_records, memory_path, ckpt),
    }

    out_json = root / "metrics_report.json"
    out_md = root / "metrics_report.md"
    out_json.write_text(json.dumps(report, indent=2))
    out_md.write_text(render_markdown(report))

    # Compact CSV tables for plotting/paper
    tables = {
        "efficiency": report["orchestration_efficiency"],
        "sla_qos_summary": {k: v for k, v in report["sla_qos"].items() if k != "by_demand_regime"},
        "learning": {k: v for k, v in report["learning_performance"].items() if k != "blocks"},
        "scaling": report["scaling_stability"],
        "adaptation": report["adaptation_speed"],
        "dreamer": report["dreamer_model_quality"],
        "memory": report["memory_quality"],
        "overhead": report["overhead"],
    }
    (root / "metrics_tables.json").write_text(json.dumps(tables, indent=2))
    print(json.dumps({"status": "ok", "json": str(out_json), "md": str(out_md)}, indent=2))
    print(json.dumps(tables, indent=2))


if __name__ == "__main__":
    main()
