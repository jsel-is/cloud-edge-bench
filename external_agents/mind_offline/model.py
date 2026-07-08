"""Neural modules for offline MIND: encoder f_phi(s) and Dueling DDQN on latent z."""

from __future__ import annotations

import torch
import torch.nn as nn


class StateEncoder(nn.Module):
    """Telemetry-aware encoder z = f_phi(s)."""

    def __init__(self, state_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)


class DuelingDQNHead(nn.Module):
    """Dueling value/advantage head operating on latent states z."""

    def __init__(self, latent_dim: int, action_dim: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, action_dim))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        features = self.shared(latent)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class MindOfflineModel(nn.Module):
    """Encoder + Dueling DDQN decision model."""

    def __init__(self, state_dim: int, latent_dim: int, action_dim: int) -> None:
        super().__init__()
        self.encoder = StateEncoder(state_dim, latent_dim)
        self.q_head = DuelingDQNHead(latent_dim, action_dim)
        self.latent_dim = latent_dim
        self.action_dim = action_dim

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        return self.encoder(states)

    def q_values(self, states: torch.Tensor) -> torch.Tensor:
        return self.q_head(self.encode(states))

    def q_values_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        return self.q_head(latent)

    def q_for_actions(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        q = self.q_values(states)
        return q.gather(1, actions.unsqueeze(1))

    def q_for_latent_actions(self, latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        q = self.q_values_from_latent(latent)
        return q.gather(1, actions.unsqueeze(1))
