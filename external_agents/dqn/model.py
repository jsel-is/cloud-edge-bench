"""Dueling Double DQN policy for external scaling control."""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DuelingDQN(nn.Module):
    def __init__(self, input_dim: int, action_dim: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.value = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.advantage = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, action_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class DuelingDDQNAgent:
    """Online Dueling Double DQN agent with replay buffer."""

    def __init__(
        self,
        observation_dim: int = 32,
        action_dim: int = 3,
        device: str = "cpu",
    ) -> None:
        self.obs_dim = observation_dim
        self.act_dim = action_dim
        self.device = torch.device(device)

        self.gamma = 0.85
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.lr = 1e-3
        self.tau = 0.32
        self.batch_size = 32
        self.memory: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=4000)

        self.policy_net = DuelingDQN(observation_dim, action_dim).to(self.device)
        self.target_net = DuelingDQN(observation_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.update_target_network()

        self.steps = 0
        self.last_loss: float | None = None

    def act(self, state: np.ndarray) -> int:
        if random.random() <= self.epsilon:
            return random.randrange(self.act_dim)

        tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def replay(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch, strict=True)

        states_t = torch.tensor(np.vstack(states), dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.tensor(
            np.vstack(next_states), dtype=torch.float32, device=self.device
        )
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.policy_net(states_t).gather(1, actions_t)
        next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
        next_q = self.target_net(next_states_t).gather(1, next_actions).detach()
        targets = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = nn.MSELoss()(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.last_loss = float(loss.item())
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return self.last_loss

    def update_target_network(self) -> None:
        for target_param, param in zip(
            self.target_net.parameters(),
            self.policy_net.parameters(),
            strict=True,
        ):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def train_step(self) -> None:
        self.update_target_network()

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy": self.policy_net.state_dict(),
                "target": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps": self.steps,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy"])
        self.target_net.load_state_dict(checkpoint["target"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
        self.steps = int(checkpoint.get("steps", 0))

    def reset(self) -> None:
        """Reinitialize policy, replay memory, and exploration (ε=1)."""
        self.epsilon = 1.0
        self.steps = 0
        self.last_loss = None
        self.memory.clear()
        self.policy_net = DuelingDQN(self.obs_dim, self.act_dim).to(self.device)
        self.target_net = DuelingDQN(self.obs_dim, self.act_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.update_target_network()
