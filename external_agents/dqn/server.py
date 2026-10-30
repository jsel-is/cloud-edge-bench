"""HTTP server exposing the external Dueling DDQN controller."""

from __future__ import annotations

import atexit
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from external_agents.dqn.model import DuelingDDQNAgent
from external_agents.dqn.reward import reward_from_observation
from controllers.targets import pick_scaling_target
from telemetry.schemas.config import get_settings, load_encoder_config

OBSERVATION_DIM = int(
    os.environ.get("CEB_AGENT_OBS_DIM", str(load_encoder_config().embedding_dim))
)
ACTION_DIM = 3
ACTION_NAMES = ("scale_down", "maintain", "scale_up")

if torch.backends.mps.is_available():
    _default_device = "mps"
else:
    _default_device = "cpu"
_device = os.environ.get("CEB_AGENT_DEVICE", _default_device)
_EVAL_MODE = os.environ.get("CEB_AGENT_EVAL_MODE", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
_AGENT_NAME = "dueling-ddqn"
_agent = DuelingDDQNAgent(observation_dim=OBSERVATION_DIM, action_dim=ACTION_DIM, device=_device)

_prev_state: np.ndarray | None = None
_prev_action: int | None = None
_target_service: str = "frontend"
_steps_since_target_sync = 0


class ActRequest(BaseModel):
    experiment_id: str = "exp_001"
    timestamp: str = ""
    observation_type: str = "embedding"
    observation: dict[str, Any] = Field(default_factory=dict)
    action_space: dict[str, Any] = Field(default_factory=dict)


def _checkpoint_dir() -> Path:
    settings = get_settings()
    path = settings.data_dir / "logs" / "agents" / "dueling_ddqn"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _checkpoint_path() -> Path:
    return _checkpoint_dir() / "checkpoint.pt"


def _legacy_checkpoint_path() -> Path:
    settings = get_settings()
    return settings.data_dir / "logs" / "agents" / "dqn" / "checkpoint.pt"


def _load_checkpoint() -> None:
    path = _checkpoint_path()
    if not path.exists():
        legacy = _legacy_checkpoint_path()
        if legacy.exists():
            path = legacy
    if not path.exists():
        return
    try:
        _agent.load(str(path))
    except (RuntimeError, ValueError) as exc:
        # Older 32-dim checkpoints are incompatible after Graph Transformer wiring.
        import logging

        logging.getLogger(__name__).warning(
            "checkpoint_load_skipped obs_dim=%s path=%s error=%s",
            OBSERVATION_DIM,
            path,
            exc,
        )


def _save_checkpoint() -> None:
    _agent.save(str(_checkpoint_path()))


def _archive_checkpoint(path: Path) -> str | None:
    if not path.exists():
        return None
    backup_dir = _checkpoint_dir() / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"checkpoint_before_reset_{ts}.pt"
    backup_path.write_bytes(path.read_bytes())
    path.unlink(missing_ok=True)
    return str(backup_path)


def _reset_agent_state() -> None:
    global _prev_state, _prev_action, _target_service, _steps_since_target_sync
    _agent.reset()
    _prev_state = None
    _prev_action = None
    _target_service = "frontend"
    _steps_since_target_sync = 0


def _extract_state(payload: ActRequest) -> np.ndarray:
    obs = payload.observation
    embedding = obs.get("embedding")
    if isinstance(embedding, list) and embedding:
        vector = [float(v) for v in embedding]
    else:
        metrics = obs.get("metrics") or {}
        vector = [float(v) for v in metrics.values()]

    state = np.zeros(OBSERVATION_DIM, dtype=np.float32)
    if vector:
        length = min(OBSERVATION_DIM, len(vector))
        state[:length] = np.array(vector[:length], dtype=np.float32)
    return state


def _pick_target_service(payload: ActRequest) -> str:
    services = [str(s) for s in (payload.action_space.get("target_services") or []) if s]
    if not services:
        return _target_service
    return pick_scaling_target(services, payload.observation, _steps_since_target_sync)


def create_app() -> FastAPI:
    app = FastAPI(title="External Dueling DDQN Controller", version="1.0.0")
    _load_checkpoint()
    if _EVAL_MODE:
        _agent.epsilon = 0.0
    else:
        atexit.register(_save_checkpoint)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "controller": _AGENT_NAME,
            "device": str(_device),
            "epsilon": round(_agent.epsilon, 4),
            "steps": _agent.steps,
            "memory": len(_agent.memory),
            "eval_mode": _EVAL_MODE,
        }

    @app.get("/checkpoint")
    def checkpoint_info() -> dict[str, Any]:
        path = _checkpoint_path()
        return {
            "path": str(path),
            "exists": path.exists(),
            "steps": _agent.steps,
            "epsilon": round(_agent.epsilon, 4),
            "memory_size": len(_agent.memory),
            "last_loss": _agent.last_loss,
            "device": str(_device),
            "eval_mode": _EVAL_MODE,
        }

    @app.post("/checkpoint/save")
    def checkpoint_save() -> dict[str, Any]:
        if _EVAL_MODE:
            return {
                "saved": False,
                "reason": "checkpoint mutation disabled in evaluation mode",
                "steps": _agent.steps,
            }
        _save_checkpoint()
        path = _checkpoint_path()
        return {"saved": True, "path": str(path), "steps": _agent.steps}

    @app.post("/checkpoint/reset")
    def checkpoint_reset() -> dict[str, Any]:
        if _EVAL_MODE:
            return {
                "reset": False,
                "reason": "checkpoint mutation disabled in evaluation mode",
                "steps": _agent.steps,
            }
        archived = _archive_checkpoint(_checkpoint_path())
        legacy = _legacy_checkpoint_path()
        if legacy.exists():
            legacy.unlink()
        _reset_agent_state()
        return {
            "reset": True,
            "epsilon": round(_agent.epsilon, 4),
            "steps": _agent.steps,
            "memory": len(_agent.memory),
            "archived_checkpoint": archived,
        }

    @app.post("/act")
    def act(payload: ActRequest) -> dict[str, Any]:
        global _prev_state, _prev_action, _target_service, _steps_since_target_sync

        state = _extract_state(payload)
        target = _pick_target_service(payload)
        _target_service = target

        if not _EVAL_MODE and _prev_state is not None and _prev_action is not None:
            reward = reward_from_observation(payload.observation, _prev_action)
            _agent.remember(_prev_state, _prev_action, reward, state, done=False)
            _agent.replay()
            if _agent.steps % 10 == 0:
                _agent.train_step()

        action_idx = _agent.act(state)
        _prev_state = state
        _prev_action = action_idx
        _steps_since_target_sync += 1
        if not _EVAL_MODE:
            _agent.steps += 1

        if not _EVAL_MODE and _agent.steps % 50 == 0:
            _save_checkpoint()

        return {
            "action": ACTION_NAMES[action_idx],
            "target_service": target,
            "confidence": round(max(0.0, 1.0 - _agent.epsilon), 3),
            "metadata": {
                "controller": _AGENT_NAME,
                "action_idx": action_idx,
                "epsilon": round(_agent.epsilon, 4),
                "loss": _agent.last_loss,
                "eval_mode": _EVAL_MODE,
            },
        }

    return app


app = create_app()
