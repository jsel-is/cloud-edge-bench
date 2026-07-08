"""Inference helpers for offline MIND checkpoints (confidence-aware action selection)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from external_agents.mind_offline.config import MindOfflineConfig
from external_agents.mind_offline.losses import (
    policy_confidence,
    policy_distribution,
    policy_entropy,
)
from external_agents.mind_offline.model import MindOfflineModel

ACTION_NAMES = ("scale_down", "maintain", "scale_up")


class MindOfflinePolicy:
    """Deploy-time wrapper with entropy/confidence gating (Eq. 34)."""

    def __init__(self, model: MindOfflineModel, config: MindOfflineConfig) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, path: Path, device: str = "cpu") -> MindOfflinePolicy:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = MindOfflineConfig(
            state_dim=int(checkpoint.get("state_dim", 32)),
            latent_dim=int(checkpoint.get("latent_dim", 64)),
            action_dim=int(checkpoint.get("action_dim", 3)),
            device=device,
        )
        model = MindOfflineModel(config.state_dim, config.latent_dim, config.action_dim).to(device)
        model.encoder.load_state_dict(checkpoint["encoder"])
        model.q_head.load_state_dict(checkpoint["policy"])
        model.eval()
        return cls(model, config)

    def act(self, state: np.ndarray | list[float]) -> dict[str, object]:
        cfg = self.config
        tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model.q_values(tensor)
            probs = policy_distribution(q_values, cfg.entropy_temperature)
            entropy = float(policy_entropy(probs).item())
            confidence = float(policy_confidence(probs).item())
            action_idx = int(q_values.argmax(dim=1).item())

        confident = entropy <= cfg.entropy_max and confidence >= cfg.confidence_min
        safe_action = 1  # maintain
        chosen = action_idx if confident else safe_action

        return {
            "action": ACTION_NAMES[chosen],
            "action_idx": chosen,
            "candidate_action": ACTION_NAMES[action_idx],
            "confidence": round(confidence, 4),
            "entropy": round(entropy, 4),
            "confident": confident,
            "q_values": [round(float(v), 4) for v in q_values.squeeze(0).tolist()],
        }
