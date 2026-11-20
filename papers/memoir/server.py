"""FastAPI server exposing MEMOIR as an external controller for Cloud-Edge Bench."""

from __future__ import annotations

import atexit
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import (
    DreamerController,
    apply_scaling_action,
    delta_to_action,
)
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.live_logger import LiveMetricsLogger
from papers.memoir.llm_supervisor import LLMSupervisor
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.quality import overprovision_from_util, quality_score
from papers.memoir.reward import compute_reward
from papers.memoir.state import (
    build_cognitive_context,
    build_observation,
    build_memory_embedding,
    build_telemetry,
    extract_service_features,
)

try:
    from controllers.targets import pick_scaling_target
except Exception:  # pragma: no cover

    def pick_scaling_target(
        services: list[str],
        observation: dict[str, Any],
        step_index: int,
    ) -> str:
        if not services:
            return "frontend"
        return services[step_index % len(services)]


ACTION_NAMES = ("scale_down", "maintain", "scale_up")

def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


_config = MemoirConfig(
    llm_provider=os.environ.get("CEB_LLM_PROVIDER", "ollama"),
    llm_base_url=os.environ.get("CEB_LLM_BASE_URL", "http://localhost:11434"),
    llm_model=os.environ.get("CEB_LLM_MODEL", "qwen3:1.7b"),
    llm_interval_seconds=float(os.environ.get("CEB_MEMOIR_LLM_INTERVAL", "60")),
    device=os.environ.get("CEB_AGENT_DEVICE", "cpu"),
    data_dir=Path(os.environ.get("CEB_MEMOIR_DATA", "storage/logs/agents/memoir")),
    lipschitz_world_model=_env_flag("CEB_MEMOIR_LIPSCHITZ", True),
    imagination_decision_margin=float(os.environ.get("CEB_MEMOIR_DECISION_MARGIN", "0.05")),
    mop_enabled=_env_flag("CEB_MEMOIR_MOP_ENABLED", False),
    mop_llm_hypotheses=_env_flag("CEB_MEMOIR_MOP_LLM_ASSISTED", False),
)
_config.ensure_dirs()

_LIVE_DIR = Path(os.environ.get("CEB_MEMOIR_LIVE_DIR", str(_config.data_dir / "live")))
_live = LiveMetricsLogger(
    _LIVE_DIR, step_format=os.environ.get("CEB_MEMOIR_LIVE_STEP_FORMAT", "csv")
)

# State dim: 4 service + 6 cpu + 6 mem + 5 guidance = 21
_OBS_DIM = int(os.environ.get("CEB_MEMOIR_OBS_DIM", "21"))
_controller = DreamerController(obs_dim=_OBS_DIM, config=_config)
_memory = OrchestrationMemory(_config)
_supervisor = LLMSupervisor(_config)

# Disabled by default: no MoP worker, imports, logs, or changes to policy state.
# shadow → async logging only; active → sync MoP/Decisions can override /act.
_mop_runner = None
_mop_active = None
if _config.mop_enabled:
    try:
        from papers.memoir.intervention.schema import MoPConfig

        _mop_cfg = MoPConfig.from_env()
        if _mop_cfg.mode == "active":
            from papers.memoir.intervention.active import MoPActiveController

            _mop_active = MoPActiveController(_mop_cfg, _config.data_dir)
            atexit.register(_mop_active.close)
        else:
            from papers.memoir.intervention.mixture.orchestrator import ShadowRunner

            _mop_runner = ShadowRunner(_mop_cfg, _config.data_dir)
            atexit.register(_mop_runner.close)
    except Exception:
        logging.getLogger(__name__).exception("MEMOIR-MoP initialization failed; legacy controller remains active")

_prev_obs: np.ndarray | None = None
_prev_action: int | None = None
_prev_replicas_before: int | None = None
_prev_replicas_after: int | None = None
_prev_guidance: StrategicGuidance | None = None
_prev_mem_emb: np.ndarray | None = None
_prev_target_service: str | None = None
_target_service: str = "frontend"
_steps_since_target_sync: int = 0
_guidance: StrategicGuidance = StrategicGuidance(imax=_config.default_imax)
_last_guidance_fingerprint: str | None = None

_MEMORY_PATH = _config.data_dir / "memory.json"
_CKPT_PATH = _config.data_dir / "checkpoint.pt"

if _MEMORY_PATH.exists():
    _memory.load(_MEMORY_PATH)
if _CKPT_PATH.exists():
    try:
        _controller.load(str(_CKPT_PATH))
    except Exception:  # noqa: BLE001
        pass

app = FastAPI(title="MEMOIR Orchestrator", version="0.1.0")
_live.log_event("server_start", live_dir=str(_LIVE_DIR), llm_model=_config.llm_model)


class ActRequest(BaseModel):
    experiment_id: str = "exp_001"
    timestamp: str = ""
    observation_type: str = "embedding"
    observation: dict[str, Any] = Field(default_factory=dict)
    action_space: dict[str, Any] = Field(default_factory=dict)


def _save_all() -> None:
    _memory.save(_MEMORY_PATH)
    _controller.save(str(_CKPT_PATH))


atexit.register(_save_all)


def _max_replicas(action_space: dict[str, Any]) -> int:
    return max(1, int(action_space.get("max_replicas") or _config.default_imax))


def _min_replicas(action_space: dict[str, Any]) -> int:
    return max(1, int(action_space.get("min_replicas") or 1))


def _efficiency(cpu_pct: float, mem_pct: float, replicas: int) -> float:
    util = max(cpu_pct, mem_pct) / 100.0
    if replicas <= 0:
        return 0.0
    return float(max(0.0, min(1.0, util)))


def _maybe_log_guidance_change(experiment_id: str) -> None:
    global _last_guidance_fingerprint
    g = _guidance.to_dict()
    fingerprint = json_dumps_stable(g)
    if fingerprint == _last_guidance_fingerprint:
        return
    _last_guidance_fingerprint = fingerprint
    _live.log_llm(
        {
            "experiment_id": experiment_id,
            "guidance": g,
            "source": _guidance.source,
            "steps": _controller.steps,
        }
    )


def json_dumps_stable(obj: dict[str, Any]) -> str:
    import json

    return json.dumps(obj, sort_keys=True, default=str)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "controller": "memoir",
        "steps": _controller.steps,
        "epsilon": round(_controller.epsilon, 4),
        "memory_size": len(_memory),
        "guidance": _guidance.to_dict(),
        "llm_model": _config.llm_model,
        "obs_dim": _OBS_DIM,
        "action_dim": 3,
        "live_dir": str(_LIVE_DIR),
        "lipschitz_world_model": bool(_config.lipschitz_world_model),
        "imagination_decision_margin": float(_config.imagination_decision_margin),
    }


def _pick_target_service(observation: dict[str, Any], action_space: dict[str, Any]) -> str:
    """Rotate among hottest services in the controller's target scope (same as DDQN)."""
    global _steps_since_target_sync
    services = [str(s) for s in (action_space.get("target_services") or []) if s]
    if not services:
        return _target_service
    chosen = pick_scaling_target(services, observation, _steps_since_target_sync)
    _steps_since_target_sync += 1
    return chosen or _target_service


@app.post("/act")
def act(req: ActRequest) -> dict[str, Any]:
    global _prev_obs, _prev_action, _prev_replicas_before, _prev_replicas_after
    global _prev_guidance, _prev_mem_emb, _prev_target_service
    global _target_service, _guidance

    t0 = time.perf_counter()
    observation = req.observation or {}
    action_space = req.action_space or {}
    max_r = _max_replicas(action_space)
    min_r = _min_replicas(action_space)

    try:
        _target_service = _pick_target_service(observation, action_space)
    except Exception:  # noqa: BLE001
        pass

    # The current observation is the outcome of the previously executed action.
    # Attribute reward and memory quality before selecting the next action.
    observed_reward: float | None = None
    if (
        _prev_obs is not None
        and _prev_action is not None
        and _prev_replicas_before is not None
        and _prev_guidance is not None
        and _prev_target_service is not None
    ):
        outcome_telemetry = build_telemetry(
            observation,
            _prev_target_service,
            replica_norm=float(_prev_guidance.imax),
        )
        outcome_obs = build_observation(
            outcome_telemetry,
            np.asarray(_prev_guidance.as_vector(), dtype=np.float32),
        )
        if outcome_obs.shape[0] < _OBS_DIM:
            outcome_obs = np.pad(outcome_obs, (0, _OBS_DIM - outcome_obs.shape[0]))
        else:
            outcome_obs = outcome_obs[:_OBS_DIM]

        outcome_svc = extract_service_features(observation, _prev_target_service)
        observed_replicas = int(outcome_svc["replicas"])
        if observed_replicas < 1 and _prev_replicas_after is not None:
            observed_replicas = _prev_replicas_after
        prev_delta = int(np.clip(_prev_action - 1, -1, 1))
        observed_reward = compute_reward(
            observation,
            prev_delta,
            replicas_before=_prev_replicas_before,
            replicas_after=observed_replicas,
            guidance=_prev_guidance,
            target_service=_prev_target_service,
            config=_config,
        )
        _controller.push(
            _prev_obs,
            _prev_action,
            observed_reward,
            outcome_obs,
            done=False,
        )

        violation = (
            min(
                1.0,
                max(0.0, (outcome_svc["p95_ms"] - 200.0) / 200.0),
            )
            if outcome_svc["p95_ms"] > 0
            else outcome_svc["pressure"]
        )
        if outcome_svc["success_pct"] < 95.0:
            violation = max(
                violation, (100.0 - outcome_svc["success_pct"]) / 100.0
            )
        overprov = overprovision_from_util(
            outcome_svc["cpu_pct"],
            outcome_svc["mem_pct"],
            observed_replicas,
        )
        outcome_q = quality_score(
            violation_ratio=violation,
            overprovision=overprov,
            delta_replicas=float(observed_replicas - _prev_replicas_before),
            config=_config,
        )
        if _prev_mem_emb is not None:
            _memory.add(
                _prev_mem_emb,
                _prev_action,
                outcome_q.z,
                metadata={
                    "service": _prev_target_service,
                    "experiment_id": req.experiment_id,
                    "reward": observed_reward,
                    "guidance": _prev_guidance.to_dict(),
                    "quality": outcome_q.z,
                },
            )

    t_faiss = time.perf_counter()
    mem_emb = build_memory_embedding(observation, _target_service, dim=int(_config.memory_dim))
    retrieved = _memory.retrieve(mem_emb)
    faiss_ms = (time.perf_counter() - t_faiss) * 1000.0

    cognitive = build_cognitive_context(observation, _target_service, retrieved)
    if _config.mop_enabled and _config.mop_llm_hypotheses:
        cognitive["intervention_telemetry"] = (observation.get("metadata") or {}).get("mop") or {}

    def _request_guidance() -> np.ndarray:
        """Dreamer requests long-horizon guidance (LLM supervisor, async refresh)."""
        global _guidance
        _guidance = _supervisor.maybe_refresh(cognitive, max_replicas=max_r)
        _guidance.imin = max(min_r, _guidance.imin)
        _guidance.imax = min(max_r, max(_guidance.imax, _guidance.imin))
        _maybe_log_guidance_change(req.experiment_id)
        return np.asarray(_guidance.as_vector(), dtype=np.float32)

    telemetry = build_telemetry(
        observation,
        _target_service,
        replica_norm=float(max_r),
    )
    svc = extract_service_features(observation, _target_service)
    replicas_before = int(svc["replicas"])

    t_dreamer = time.perf_counter()
    action_idx, obs = _controller.act_with_guidance(
        telemetry,
        _request_guidance,
        explore=True,
    )
    if obs.shape[0] != _OBS_DIM:
        if obs.shape[0] < _OBS_DIM:
            obs = np.pad(obs, (0, _OBS_DIM - obs.shape[0]))
        else:
            obs = obs[:_OBS_DIM]
    replicas_after = apply_scaling_action(
        action_idx,
        replicas_before,
        min_replicas=_guidance.imin,
        max_replicas=_guidance.imax,
    )
    # Recompute delta after clipping (still constrained to {-1,0,+1})
    delta = int(np.clip(replicas_after - replicas_before, -1, 1))
    action_idx = delta_to_action(delta)
    action_name = ACTION_NAMES[action_idx]
    dreamer_ms = (time.perf_counter() - t_dreamer) * 1000.0

    reward = compute_reward(
        observation,
        delta,
        replicas_before=replicas_before,
        replicas_after=replicas_after,
        guidance=_guidance,
        target_service=_target_service,
        config=_config,
    )

    # Preview current action quality for the response; persistent attribution is
    # delayed until the next observation reveals this action's actual outcome.
    violation = min(1.0, max(0.0, (svc["p95_ms"] - 200.0) / 200.0)) if svc["p95_ms"] > 0 else svc["pressure"]
    if svc["success_pct"] < 95.0:
        violation = max(violation, (100.0 - svc["success_pct"]) / 100.0)
    overprov = overprovision_from_util(svc["cpu_pct"], svc["mem_pct"], replicas_after)
    q = quality_score(
        violation_ratio=violation,
        overprovision=overprov,
        delta_replicas=float(delta),
        config=_config,
    )
    mean_retrieved_z = float(np.mean([it.quality for it in retrieved])) if retrieved else 0.0
    if retrieved:
        query = np.asarray(mem_emb, dtype=np.float32)
        query /= float(np.linalg.norm(query)) + 1e-8
        similarities = [
            float(np.dot(query, np.asarray(item.state, dtype=np.float32)))
            for item in retrieved
        ]
        mean_retrieval_similarity = float(np.mean(similarities))
    else:
        mean_retrieval_similarity = 0.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    now = time.time()
    _live.log_step(
        {
            "timestamp": now,
            "wall_time_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "experiment_id": req.experiment_id,
            "target_service": _target_service,
            "action": action_name,
            "action_delta": delta,
            "replicas_before": replicas_before,
            "replicas_after": replicas_after,
            "cpu_pct": svc["cpu_pct"],
            "mem_pct": svc["mem_pct"],
            "p95_ms": svc["p95_ms"],
            "success_pct": svc["success_pct"],
            "pressure": svc["pressure"],
            "reward": reward,
            "quality_z": q.z,
            "s_sla": q.sla,
            "s_res": q.res,
            "s_stab": q.stab,
            "efficiency": _efficiency(svc["cpu_pct"], svc["mem_pct"], replicas_after),
            "overprovision": overprov,
            "sla_violation": violation,
            "imin": _guidance.imin,
            "imax": _guidance.imax,
            "omega_lat": _guidance.omega_lat,
            "omega_res": _guidance.omega_res,
            "omega_stab": _guidance.omega_stab,
            "guidance_source": _guidance.source,
            "retrieved_count": len(retrieved),
            "mean_retrieved_z": mean_retrieved_z,
            "mean_retrieval_similarity": mean_retrieval_similarity,
            "dreamer_ms": round(dreamer_ms, 3),
            "faiss_ms": round(faiss_ms, 3),
            "total_decision_ms": round(total_ms, 3),
            "epsilon": _controller.epsilon,
            "steps": _controller.steps,
            "memory_size": len(_memory),
        }
    )

    _prev_obs = obs
    _prev_action = action_idx
    _prev_replicas_before = replicas_before
    _prev_replicas_after = replicas_after
    _prev_guidance = StrategicGuidance.from_dict(
        _guidance.to_dict(), default_imax=_guidance.imax
    )
    _prev_mem_emb = np.asarray(mem_emb, dtype=np.float32).copy()
    _prev_target_service = _target_service

    if _controller.steps % 25 == 0:
        _save_all()

    mop_meta: dict[str, Any] = {"mode": "disabled", "executed_by_mop": False}
    if _mop_active is not None:
        try:
            from papers.memoir.intervention.schema import DreamerDecision

            applied = _mop_active.maybe_override(
                observation,
                action_space,
                experiment_id=req.experiment_id,
                timestamp=now,
                dreamer=DreamerDecision(
                    _target_service, action_idx, replicas_after, dreamer_ms
                ),
                replicas_before=replicas_before,
                min_replicas=min_r,
                max_replicas=max_r,
                hypotheses=_supervisor.bottleneck_hypotheses,
            )
            if applied:
                action_idx = int(applied["action_idx"])
                action_name = str(applied["action_name"])
                delta = int(applied["delta"])
                replicas_after = int(applied["replicas_after"])
                _target_service = str(applied["target_service"])
                _prev_action = action_idx
                _prev_replicas_after = replicas_after
                _prev_target_service = _target_service
                mop_meta = {
                    "mode": "active",
                    "executed_by_mop": True,
                    "override_action": action_name,
                    "override_service": _target_service,
                    "override_replicas": replicas_after,
                }
            else:
                mop_meta = {"mode": "active", "executed_by_mop": False}
        except Exception:
            logging.getLogger(__name__).exception(
                "MEMOIR-MoP active override failed; returning original Dreamer action"
            )
            mop_meta = {"mode": "active", "executed_by_mop": False, "error": True}
    elif _mop_runner is not None:
        try:
            from papers.memoir.intervention.schema import DreamerDecision

            _mop_runner.submit(
                observation, action_space, experiment_id=req.experiment_id,
                timestamp=now,
                dreamer=DreamerDecision(_target_service, action_idx, replicas_after, dreamer_ms),
                hypotheses=_supervisor.bottleneck_hypotheses,
            )
            mop_meta = {"mode": "shadow", "executed_by_mop": False}
        except Exception:
            logging.getLogger(__name__).exception("MEMOIR-MoP submission failed; returning original Dreamer action")

    return {
        "action": action_name,
        # Top-level fields required by ControllerAction.from_response().
        "target_service": _target_service,
        "replicas": replicas_after,
        "confidence": 1.0 - _controller.epsilon,
        "metadata": {
            "controller": "memoir",
            "action_value": delta,
            "action_index": action_idx,
            "target_service": _target_service,
            "replicas_before": replicas_before,
            "desired_replicas": replicas_after,
            **({"mop": mop_meta} if _config.mop_enabled else {}),
            "reward_preview": reward,
            "quality": q.z,
            "guidance": _guidance.to_dict(),
            "retrieved": len(retrieved),
            "timestamp": now,
            "timings_ms": {
                "dreamer": round(dreamer_ms, 3),
                "faiss": round(faiss_ms, 3),
                "total": round(total_ms, 3),
            },
        },
    }


@app.post("/reset")
def reset() -> dict[str, Any]:
    global _prev_obs, _prev_action, _prev_replicas_before, _prev_replicas_after
    global _prev_guidance, _prev_mem_emb, _prev_target_service
    global _target_service, _steps_since_target_sync
    _controller.reset_latent()
    _prev_obs = None
    _prev_action = None
    _prev_replicas_before = None
    _prev_replicas_after = None
    _prev_guidance = None
    _prev_mem_emb = None
    _prev_target_service = None
    _target_service = "frontend"
    _steps_since_target_sync = 0
    _live.log_event("reset", steps=_controller.steps)
    return {"status": "reset"}


@app.post("/checkpoint")
@app.post("/checkpoint/save")
def checkpoint() -> dict[str, Any]:
    _save_all()
    _live.log_event("checkpoint", steps=_controller.steps, memory=len(_memory))
    return {"status": "saved", "memory": len(_memory), "steps": _controller.steps, "path": str(_CKPT_PATH)}
