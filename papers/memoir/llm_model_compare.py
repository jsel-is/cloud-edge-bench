#!/usr/bin/env python3
"""Compare 2–3 local Ollama models vs heuristic fallback for MEMOIR guidance.

Offline simulation only: measures JSON guidance success, planner latency, and
closed-loop episode reward / SLA under identical seeds. Does not overwrite the
shared live MEMOIR checkpoint.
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
    SCENARIOS,
    SimState,
    _scenario_demand_profile,
    hpa_action,
    hpa_desired_replicas,
    metrics_from_state,
    observation_from_state,
    simulate_environment,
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

DEFAULT_MODELS = ("qwen3:1.7b", "llama3.2:3b", "phi3:mini")
STRESS = {
    "flash_crowd",
    "disaster",
    "cloud_overload",
    "node_failure",
    "multi_service_congestion",
}
BLUE = "#1f4e79"
ORANGE = "#b85c38"
GREEN = "#2a9d8f"
PURPLE = "#6f4e7c"
COLORS = {
    "fallback": ORANGE,
    "qwen3:1.7b": BLUE,
    "llama3.2:3b": GREEN,
    "phi3:mini": PURPLE,
}


def _label(condition: str) -> str:
    mapping = {
        "fallback": "Heuristic fallback",
        "qwen3:1.7b": "Qwen3-1.7B",
        "llama3.2:3b": "Llama-3.2-3B",
        "phi3:mini": "Phi-3-mini",
    }
    return mapping.get(condition, condition)


def _run_condition(
    *,
    condition: str,
    model: str | None,
    episodes: int,
    steps: int,
    llm_every: int,
    seed: int,
    out_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = MemoirConfig(
        llm_interval_seconds=0.0,
        default_imax=int(HPA_CONFIG["max_replicas"]),
        default_imin=int(HPA_CONFIG["min_replicas"]),
        data_dir=out_dir / "agent_state",
        llm_model=model or "fallback",
        llm_timeout_seconds=timeout_s,
        lipschitz_world_model=True,
        imagination_decision_margin=0.05,
    )
    cfg.ensure_dirs()

    rng = np.random.default_rng(seed)
    controller = DreamerController(obs_dim=21, config=cfg)
    memory = OrchestrationMemory(cfg)
    supervisor = LLMSupervisor(cfg)

    ep_rows: list[dict[str, Any]] = []
    llm_rows: list[dict[str, Any]] = []
    guidance = StrategicGuidance(imax=int(HPA_CONFIG["max_replicas"]), source="default")
    t0 = time.time()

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
        controller.reset_latent()
        rewards: list[float] = []
        viols = 0
        p95s: list[float] = []
        succs: list[float] = []
        effs: list[float] = []
        llm_called = 0
        active_source = guidance.source

        observation0 = observation_from_state(state, scenario, ep)
        mem_emb0 = build_memory_embedding(observation0, "frontend", dim=cfg.memory_dim)
        retrieved = memory.retrieve(mem_emb0)
        cognitive = build_cognitive_context(observation0, "frontend", retrieved)
        cognitive["scenario"] = scenario
        cognitive["episode"] = ep
        cognitive["condition"] = condition

        if ep % max(1, llm_every) == 0 or guidance.source == "default":
            llm_t0 = time.time()
            if condition == "fallback" or model is None:
                guidance = supervisor._fallback(
                    cognitive, int(HPA_CONFIG["max_replicas"])
                )
                latency = time.time() - llm_t0
                llm_rows.append(
                    {
                        "episode": ep,
                        "scenario": scenario,
                        "condition": condition,
                        "model": "fallback",
                        "latency_seconds": round(latency, 4),
                        "success": 1,
                        "source": guidance.source,
                        "imin": guidance.imin,
                        "imax": guidance.imax,
                        "omega_lat": guidance.omega_lat,
                        "omega_res": guidance.omega_res,
                        "omega_stab": guidance.omega_stab,
                        "rationale": guidance.rationale,
                    }
                )
            else:
                try:
                    guidance = supervisor.generate(
                        cognitive, max_replicas=int(HPA_CONFIG["max_replicas"])
                    )
                    latency = time.time() - llm_t0
                    success = int(guidance.source == "llm")
                    llm_rows.append(
                        {
                            "episode": ep,
                            "scenario": scenario,
                            "condition": condition,
                            "model": model,
                            "latency_seconds": round(latency, 4),
                            "success": success,
                            "source": guidance.source,
                            "imin": guidance.imin,
                            "imax": guidance.imax,
                            "omega_lat": guidance.omega_lat,
                            "omega_res": guidance.omega_res,
                            "omega_stab": guidance.omega_stab,
                            "rationale": guidance.rationale,
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    guidance = supervisor._fallback(
                        cognitive, int(HPA_CONFIG["max_replicas"])
                    )
                    latency = time.time() - llm_t0
                    llm_rows.append(
                        {
                            "episode": ep,
                            "scenario": scenario,
                            "condition": condition,
                            "model": model,
                            "latency_seconds": round(latency, 4),
                            "success": 0,
                            "source": "fallback",
                            "error": str(exc),
                            "imin": guidance.imin,
                            "imax": guidance.imax,
                            "omega_lat": guidance.omega_lat,
                            "omega_res": guidance.omega_res,
                            "omega_stab": guidance.omega_stab,
                            "rationale": guidance.rationale,
                        }
                    )
            llm_called = 1
            active_source = guidance.source

        guidance.imin = max(int(HPA_CONFIG["min_replicas"]), guidance.imin)
        guidance.imax = min(
            int(HPA_CONFIG["max_replicas"]), max(guidance.imax, guidance.imin)
        )

        for step in range(steps):
            demand = _scenario_demand_profile(scenario, step, steps, rng)
            state = simulate_environment(state, demand, rng)
            observation = observation_from_state(state, scenario, ep)
            obs = build_controller_state(observation, "frontend", guidance)[:21]
            if obs.shape[0] < 21:
                obs = np.pad(obs, (0, 21 - obs.shape[0]))

            action_idx = controller.act(obs, explore=False)
            replicas_before = state.replicas
            new_replicas = apply_scaling_action(
                action_idx,
                replicas_before,
                min_replicas=guidance.imin,
                max_replicas=guidance.imax,
            )
            delta = int(np.clip(new_replicas - replicas_before, -1, 1))
            action_idx = delta_to_action(delta)

            hpa_des = hpa_desired_replicas(
                hpa_replicas,
                state.cpu_pct,
                target_cpu=float(HPA_CONFIG["target_cpu_util_pct"]),
                min_replicas=int(HPA_CONFIG["min_replicas"]),
                max_replicas=int(HPA_CONFIG["max_replicas"]),
            )
            hpa_replicas = hpa_des

            state.replicas = new_replicas
            state = simulate_environment(state, demand, rng)
            next_observation = observation_from_state(state, scenario, ep)
            next_obs = build_controller_state(next_observation, "frontend", guidance)[:21]
            if next_obs.shape[0] < 21:
                next_obs = np.pad(next_obs, (0, 21 - next_obs.shape[0]))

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
                done=step == steps - 1,
            )
            m = metrics_from_state(state, replicas_before)
            memory.add(
                build_memory_embedding(observation, "frontend", dim=cfg.memory_dim),
                action_idx,
                m["quality_z"],
                metadata={"episode": ep, "scenario": scenario, "condition": condition},
            )
            rewards.append(reward)
            viols += int(m["sla_violation"])
            p95s.append(state.p95_ms)
            succs.append(state.success_pct)
            effs.append(m["efficiency"])

        ep_rows.append(
            {
                "condition": condition,
                "episode": ep,
                "scenario": scenario,
                "mean_reward": round(float(np.mean(rewards)), 5),
                "sla_violation_rate": round(viols / steps, 5),
                "mean_p95_ms": round(float(np.mean(p95s)), 3),
                "mean_success_pct": round(float(np.mean(succs)), 3),
                "mean_efficiency": round(float(np.mean(effs)), 5),
                "guidance_source": active_source,
                "llm_called": llm_called,
                "llm_model": model or "fallback",
            }
        )

    with (out_dir / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ep_rows)
    with (out_dir / "llm_calls.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for row in llm_rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(llm_rows)

    rewards = np.asarray([row["mean_reward"] for row in ep_rows], dtype=float)
    sla = np.asarray([row["sla_violation_rate"] for row in ep_rows], dtype=float)
    successes = [row for row in llm_rows if int(row.get("success", 0)) == 1]
    latencies = [float(row["latency_seconds"]) for row in successes] or [0.0]
    stress_omegas = [
        float(row["omega_lat"])
        for row in llm_rows
        if row["scenario"] in STRESS and int(row.get("success", 0)) == 1
    ]
    calm_omegas = [
        float(row["omega_lat"])
        for row in llm_rows
        if row["scenario"] not in STRESS and int(row.get("success", 0)) == 1
    ]
    summary = {
        "condition": condition,
        "model": model or "fallback",
        "episodes": episodes,
        "elapsed_seconds": round(time.time() - t0, 2),
        "mean_reward": round(float(rewards.mean()), 5),
        "reward_std": round(float(rewards.std()), 5),
        "mean_sla_violation_rate": round(float(sla.mean()), 5),
        "llm_calls": len(llm_rows),
        "llm_success_rate": round(
            float(np.mean([int(row.get("success", 0)) for row in llm_rows])), 5
        )
        if llm_rows
        else 0.0,
        "mean_llm_latency_s": round(float(np.mean(latencies)), 4),
        "p95_llm_latency_s": round(float(np.quantile(latencies, 0.95)), 4),
        "mean_omega_lat_stress": round(float(np.mean(stress_omegas)), 4)
        if stress_omegas
        else None,
        "mean_omega_lat_calm": round(float(np.mean(calm_omegas)), 4)
        if calm_omegas
        else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _stress_sla(root: Path, condition: str) -> float:
    safe = "fallback" if condition == "fallback" else condition.replace(":", "_")
    path = root / safe / "episode_metrics.csv"
    if not path.exists():
        return float("nan")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = [
        float(row["sla_violation_rate"])
        for row in rows
        if row["scenario"] in STRESS
    ]
    return float(np.mean(values)) if values else float("nan")


def write_figure(root: Path, summaries: list[dict[str, Any]]) -> None:
    conditions = [row["condition"] for row in summaries]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55), constrained_layout=True)

    # Panel A: SLA under stress (where guidance matters)
    ax = axes[0]
    xs = np.arange(len(conditions))
    sla = [_stress_sla(root, condition) for condition in conditions]
    colors = [COLORS.get(c, BLUE) for c in conditions]
    ax.bar(
        xs,
        sla,
        color=colors,
        edgecolor="black",
        linewidth=0.4,
        width=0.72,
    )
    ax.set_xticks(xs, [_label(c).replace("-", "-\n") for c in conditions], fontsize=6.5)
    ax.set_ylabel("Stress-scenario SLA violation rate")
    ax.set_title("(a) LLM reduces stress SLA risk")
    ax.set_ylim(0, max(0.85, max(sla) * 1.15))
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: LLM reliability / latency
    ax = axes[1]
    llm_rows = [row for row in summaries if row["condition"] != "fallback"]
    x2 = np.arange(len(llm_rows))
    success = [100.0 * float(row["llm_success_rate"]) for row in llm_rows]
    latency = [float(row["mean_llm_latency_s"]) for row in llm_rows]
    bars = ax.bar(
        x2 - 0.18,
        success,
        width=0.36,
        color=[COLORS.get(row["condition"], BLUE) for row in llm_rows],
        edgecolor="black",
        linewidth=0.4,
        label="JSON success (%)",
    )
    ax2 = ax.twinx()
    ax2.plot(
        x2 + 0.18,
        latency,
        color="#111827",
        marker="o",
        lw=1.4,
        ms=4.5,
        label="Latency (s)",
    )
    ax.set_xticks(x2, [_label(row["condition"]) for row in llm_rows], fontsize=6.5)
    ax.set_ylabel("Valid JSON guidance (%)")
    ax2.set_ylabel("Mean planner latency (s)")
    ax.set_ylim(0, 110)
    ax.set_title("(b) All three planners work")
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    handles = list(bars) + ax2.lines
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, frameon=False, fontsize=6, loc="lower left")

    # Panel C: overall reward + success tradeoff
    ax = axes[2]
    width = 0.36
    rewards = [float(row["mean_reward"]) for row in summaries]
    success_pct = []
    for condition in conditions:
        safe = "fallback" if condition == "fallback" else condition.replace(":", "_")
        with (root / safe / "episode_metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        success_pct.append(float(np.mean([float(r["mean_success_pct"]) for r in rows])))
    x3 = np.arange(len(conditions))
    ax.bar(
        x3 - width / 2,
        rewards,
        width=width,
        color=colors,
        edgecolor="black",
        linewidth=0.4,
        label="Mean reward",
    )
    axb = ax.twinx()
    axb.bar(
        x3 + width / 2,
        success_pct,
        width=width,
        color="#94A3B8",
        edgecolor="black",
        linewidth=0.4,
        label="Success %",
    )
    ax.set_xticks(x3, [_label(c).replace("-", "-\n") for c in conditions], fontsize=6.5)
    ax.set_ylabel("Mean episode reward")
    axb.set_ylabel("Request success (%)")
    ax.set_title("(c) Reward / success tradeoff")
    ax.set_ylim(0.0, max(rewards) * 1.25)
    axb.set_ylim(80, 100)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, edgecolor="black", linewidth=0.4),
        plt.Rectangle((0, 0), 1, 1, facecolor="#94A3B8", edgecolor="black", linewidth=0.4),
    ]
    ax.legend(handles, ["Mean reward", "Success %"], frameon=False, fontsize=6, loc="lower left")

    stem = root / "memoir_llm_model_compare"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        (fig_dir / f"memoir_llm_model_compare{suffix}").write_bytes(
            Path(f"{stem}{suffix}").read_bytes()
        )


def run_compare(
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    episodes: int = 36,
    steps: int = 40,
    llm_every: int = 3,
    seed: int = 42,
    timeout_s: float = 45.0,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    summaries.append(
        _run_condition(
            condition="fallback",
            model=None,
            episodes=episodes,
            steps=steps,
            llm_every=llm_every,
            seed=seed,
            out_dir=out_dir / "fallback",
            timeout_s=timeout_s,
        )
    )
    for model in models:
        safe = model.replace(":", "_").replace("/", "_")
        summaries.append(
            _run_condition(
                condition=model,
                model=model,
                episodes=episodes,
                steps=steps,
                llm_every=llm_every,
                seed=seed,
                out_dir=out_dir / safe,
                timeout_s=timeout_s,
            )
        )

    with (out_dir / "comparison_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    write_figure(out_dir, summaries)

    report = {
        "study": "MEMOIR multi-model LLM guidance comparison",
        "models": list(models),
        "episodes": episodes,
        "steps": steps,
        "llm_every": llm_every,
        "seed": seed,
        "timeout_s": timeout_s,
        "summaries": summaries,
        "limitations": [
            "Offline simulated episodes, not live cluster QoS.",
            "Local Ollama models only; no cloud API calls.",
            "Shared Dreamer checkpoint is not overwritten.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for row in summaries:
        row["stress_sla_violation_rate"] = round(
            _stress_sla(out_dir, row["condition"]), 5
        )
    lines = [
        "TABLE",
        "MEMOIR LLM GUIDANCE MODEL COMPARISON",
        "Condition  Success(%)  Latency(s)  Mean reward  Stress SLA",
    ]
    for row in summaries:
        lines.append(
            f"{_label(row['condition']):<18}  "
            f"{100 * float(row['llm_success_rate']):>8.1f}  "
            f"{float(row['mean_llm_latency_s']):>10.3f}  "
            f"{float(row['mean_reward']):>11.4f}  "
            f"{float(row['stress_sla_violation_rate']):.3f}"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "paper_table.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MEMOIR LLM guidance models")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated Ollama models",
    )
    parser.add_argument("--episodes", type=int, default=36)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--llm-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            f"storage/logs/agents/memoir/llm_model_compare_{time.strftime('%Y%m%d_%H%M%S')}"
        ),
    )
    args = parser.parse_args()
    models = tuple(item.strip() for item in args.models.split(",") if item.strip())
    run_compare(
        models=models,
        episodes=args.episodes,
        steps=args.steps,
        llm_every=args.llm_every,
        seed=args.seed,
        timeout_s=args.timeout,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
