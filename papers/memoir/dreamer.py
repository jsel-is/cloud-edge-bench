"""Dreamer-inspired short-horizon reactive controller (MEMOIR Sec. III-B).

Implements a compact RSSM + actor over latent imagination for actions
Δi ∈ {-1, 0, +1}, matching the paper's POMDP formulation without requiring
a full DreamerV3 stack.

Transition and reward heads can be spectrally normalized so imagined
dynamics stay Lipschitz. Executed actions then require a return margin
over ``maintain`` before a scale is applied.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from papers.memoir.config import MemoirConfig

ACTION_DIM = 3  # indices 0,1,2 → deltas -1,0,+1
MAINTAIN_ACTION = 1


def action_to_delta(action_idx: int) -> int:
    return int(action_idx) - 1


def delta_to_action(delta: int) -> int:
    return int(np.clip(delta, -1, 1) + 1)


def apply_scaling_action(
    action: int,
    current_replicas: int,
    min_replicas: int,
    max_replicas: int,
) -> int:
    """Map discrete action → clipped replica count."""
    delta = action_to_delta(action)
    target = current_replicas + delta
    return int(np.clip(target, min_replicas, max_replicas))


def build_observation(
    telemetry: np.ndarray,
    guidance: np.ndarray,
) -> np.ndarray:
    """Build short-horizon observation o_t = [x_t, g_k].

    guidance =
    [
        min_replicas,
        max_replicas,
        latency_priority,
        resource_priority,
        stability_priority,
    ]
    """
    telemetry = np.asarray(telemetry, dtype=np.float32)
    guidance = np.asarray(guidance, dtype=np.float32)
    return np.concatenate([telemetry, guidance])


class RepresentationModel(nn.Module):
    """Posterior encoder: h_t ~ p(h_t | h_{t-1}, a_{t-1}, o_t)."""

    def __init__(self, obs_dim: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + latent_dim + ACTION_DIM, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, obs: torch.Tensor, h_prev: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, h_prev, a_prev], dim=-1)
        return torch.tanh(self.net(x))


def _linear(in_features: int, out_features: int, *, lipschitz: bool) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    if not lipschitz:
        return layer
    return nn.utils.spectral_norm(layer, n_power_iterations=5)


def warmup_spectral_norm(module: nn.Module, iterations: int = 8) -> None:
    """Run dummy forwards so spectral-norm power iteration can settle."""
    with torch.no_grad():
        for child in module.modules():
            if not hasattr(child, "weight_orig") or not hasattr(child, "in_features"):
                continue
            dummy = torch.randn(
                4, int(child.in_features), device=child.weight_orig.device
            )
            for _ in range(iterations):
                child(dummy)


def calibrate_spectral_norm(module: nn.Module) -> None:
    """Rescale initial weights to unit spectral norm, then warm up."""
    with torch.no_grad():
        for child in module.modules():
            if not hasattr(child, "weight_orig"):
                continue
            sigma = torch.linalg.svdvals(child.weight_orig)[0].clamp_min(1e-6)
            child.weight_orig.div_(sigma)
    warmup_spectral_norm(module)


def _remap_spectral_state(module: nn.Module, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Load plain Linear weights into spectrally-normalized modules."""
    current = module.state_dict()
    remapped: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key in current:
            remapped[key] = value
            continue
        orig_key = f"{key}_orig" if key.endswith("weight") else ""
        if orig_key and orig_key in current:
            remapped[orig_key] = value
    return remapped


def _load_module_state(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    try:
        module.load_state_dict(state)
    except RuntimeError:
        module.load_state_dict(_remap_spectral_state(module, state), strict=False)


class TransitionModel(nn.Module):
    """Prior dynamics: ĥ_t ~ q(h_t | h_{t-1}, a_{t-1})."""

    def __init__(
        self, latent_dim: int, hidden_dim: int, *, lipschitz: bool = True
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _linear(latent_dim + ACTION_DIM, hidden_dim, lipschitz=lipschitz),
            nn.ELU(),
            _linear(hidden_dim, latent_dim, lipschitz=lipschitz),
        )

    def forward(self, h_prev: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(torch.cat([h_prev, a_prev], dim=-1)))


class RewardModel(nn.Module):
    def __init__(
        self, latent_dim: int, hidden_dim: int, *, lipschitz: bool = True
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _linear(latent_dim, hidden_dim, lipschitz=lipschitz),
            nn.ELU(),
            _linear(hidden_dim, 1, lipschitz=lipschitz),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


class Actor(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, ACTION_DIM),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool
    episode_id: int


class DreamerController:
    """Short-horizon model-based controller with latent imagination."""

    def __init__(self, obs_dim: int, config: MemoirConfig | None = None) -> None:
        self.config = config or MemoirConfig()
        self.obs_dim = obs_dim
        self.device = torch.device(self.config.device)
        ld = self.config.latent_dim
        hd = self.config.hidden_dim

        lipschitz = bool(self.config.lipschitz_world_model)
        self.repr = RepresentationModel(obs_dim, ld, hd).to(self.device)
        self.transition = TransitionModel(ld, hd, lipschitz=lipschitz).to(self.device)
        self.reward_model = RewardModel(ld, hd, lipschitz=lipschitz).to(self.device)
        if lipschitz:
            calibrate_spectral_norm(self.transition)
            calibrate_spectral_norm(self.reward_model)
        self.actor = Actor(ld, hd).to(self.device)
        self.target_transition = TransitionModel(ld, hd, lipschitz=lipschitz).to(self.device)
        self.target_reward_model = RewardModel(ld, hd, lipschitz=lipschitz).to(self.device)
        self.target_transition.load_state_dict(self.transition.state_dict())
        self.target_reward_model.load_state_dict(self.reward_model.state_dict())
        if lipschitz:
            warmup_spectral_norm(self.target_transition)
            warmup_spectral_norm(self.target_reward_model)
        self.target_transition.eval()
        self.target_reward_model.eval()
        self.target_actor = copy.deepcopy(self.actor).to(self.device).eval()
        for module in (
            self.target_transition,
            self.target_reward_model,
            self.target_actor,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

        self.world_model_opt = torch.optim.Adam(
            list(self.repr.parameters())
            + list(self.transition.parameters())
            + list(self.reward_model.parameters()),
            lr=self.config.learning_rate,
        )
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(),
            lr=self.config.actor_learning_rate,
        )
        self.replay: Deque[Transition] = deque(maxlen=self.config.replay_capacity)
        self.h = torch.zeros(1, ld, device=self.device)
        self.prev_action = torch.zeros(1, ACTION_DIM, device=self.device)
        self.steps = 0
        self.episode_id = 0
        self.epsilon = 0.3
        self.last_train_stats: dict[str, float] = {}

    def _one_hot(self, action_idx: int) -> torch.Tensor:
        a = torch.zeros(1, ACTION_DIM, device=self.device)
        a[0, int(action_idx)] = 1.0
        return a

    def reset_latent(self) -> None:
        self.h = torch.zeros(1, self.config.latent_dim, device=self.device)
        self.prev_action = torch.zeros(1, ACTION_DIM, device=self.device)
        self.episode_id += 1

    def _imagined_action_returns(
        self,
        h: torch.Tensor,
        *,
        transition: TransitionModel | None = None,
        reward_model: RewardModel | None = None,
        actor: Actor | None = None,
    ) -> torch.Tensor:
        """Discounted returns G(h, a) for each discrete first action via latent imagination.

        Rolls out ``imagination_horizon`` steps under the learned transition/reward
        models. The first action is fixed to each a ∈ {0,1,2}; subsequent actions
        follow the current actor (greedy). Returns shape ``[B, ACTION_DIM]``.
        """
        transition = transition or self.transition
        reward_model = reward_model or self.reward_model
        actor = actor or self.actor
        batch = h.size(0)
        returns = []
        for a_idx in range(ACTION_DIM):
            h_roll = h
            a = F.one_hot(
                torch.full((batch,), a_idx, device=self.device, dtype=torch.long),
                ACTION_DIM,
            ).float()
            total = torch.zeros(batch, device=self.device)
            discount = 1.0
            for _ in range(self.config.imagination_horizon):
                h_roll = transition(h_roll, a)
                r = reward_model(h_roll)
                total = total + discount * r
                discount *= self.config.gamma
                a = F.one_hot(actor(h_roll).argmax(dim=-1), ACTION_DIM).float()
            returns.append(total)
        return torch.stack(returns, dim=-1)

    def preferred_action_from_imagination(
        self, h: torch.Tensor, *, use_target: bool = False
    ) -> torch.Tensor:
        """ā_t = argmax_a G(h_t, a) under the world model (no grad).

        A scale is accepted only when its imagined advantage over maintain
        exceeds ``imagination_decision_margin``.
        """
        with torch.no_grad():
            if use_target:
                returns = self._imagined_action_returns(
                    h.detach(),
                    transition=self.target_transition,
                    reward_model=self.target_reward_model,
                    actor=self.target_actor,
                )
            else:
                returns = self._imagined_action_returns(h.detach())
            best = returns.argmax(dim=-1)
            maintain = torch.full_like(best, MAINTAIN_ACTION)
            advantage = returns.gather(-1, best.unsqueeze(-1)).squeeze(-1) - returns[
                :, MAINTAIN_ACTION
            ]
            margin = float(self.config.imagination_decision_margin)
            return torch.where(advantage > margin, best, maintain)

    @torch.no_grad()
    def estimate_transition_lipschitz(self, samples: int = 32, epsilon: float = 1e-2) -> float:
        """Finite-difference estimate of the local transition Lipschitz constant."""
        h = torch.tanh(
            torch.randn(samples, self.config.latent_dim, device=self.device)
        )
        action = F.one_hot(
            torch.zeros(samples, device=self.device, dtype=torch.long),
            ACTION_DIM,
        ).float()
        delta = F.normalize(torch.randn_like(h), dim=-1) * epsilon
        change = self.transition(h + delta, action) - self.transition(h, action)
        ratios = change.norm(dim=-1) / (delta.norm(dim=-1) + 1e-8)
        return float(ratios.max().item())

    @torch.no_grad()
    def encode(self, obs: np.ndarray) -> torch.Tensor:
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, -1)
        self.h = self.repr(o, self.h, self.prev_action)
        return self.h

    @torch.no_grad()
    def act(self, obs: np.ndarray, *, explore: bool = True) -> int:
        self.encode(obs)
        if explore and np.random.rand() < self.epsilon:
            action = int(np.random.randint(0, ACTION_DIM))
        else:
            # Select ā_t by imagined return under the world model
            action = int(self.preferred_action_from_imagination(self.h).item())
        self.prev_action = self._one_hot(action)
        self.steps += 1
        self.epsilon = max(0.05, self.epsilon * 0.9995)
        return action

    def act_with_guidance(
        self,
        telemetry: np.ndarray,
        request_guidance: Callable[[], np.ndarray],
        *,
        explore: bool = True,
    ) -> tuple[int, np.ndarray]:
        """Request LLM/strategic guidance, build o_t = [x_t, g_k], then act.

        ``request_guidance`` should call the LLM supervisor (or return the
        latest cached guidance vector). Dreamer itself stays local; the
        request is how the short-horizon policy pulls long-horizon g_k.
        """
        guidance = np.asarray(request_guidance(), dtype=np.float32)
        obs = build_observation(telemetry, guidance)
        action = self.act(obs, explore=explore)
        return action, obs

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool = False,
    ) -> dict[str, float]:
        """Store a transition and return diagnostics when an update is performed."""
        self.replay.append(
            Transition(
                obs=np.asarray(obs, dtype=np.float32),
                action=int(action),
                reward=float(reward),
                next_obs=np.asarray(next_obs, dtype=np.float32),
                done=bool(done),
                episode_id=self.episode_id,
            )
        )
        if self.steps % self.config.train_every == 0:
            self.last_train_stats = self.train_step()
            return self.last_train_stats
        return {}

    def _valid_sequence_starts(self) -> list[int]:
        """Replay offsets whose sequence never crosses an episode boundary."""
        data = list(self.replay)
        length = int(self.config.sequence_length)
        if len(data) < length:
            return []
        starts: list[int] = []
        for start in range(len(data) - length + 1):
            chunk = data[start : start + length]
            episode_id = chunk[0].episode_id
            if any(item.episode_id != episode_id for item in chunk):
                continue
            if any(item.done for item in chunk[:-1]):
                continue
            starts.append(start)
        return starts

    def _sample_sequences(self) -> list[list[Transition]]:
        starts = self._valid_sequence_starts()
        if len(starts) < self.config.batch_size:
            return []
        selected = np.random.choice(
            starts,
            size=self.config.batch_size,
            replace=False,
        )
        data = list(self.replay)
        length = int(self.config.sequence_length)
        return [data[int(start) : int(start) + length] for start in selected]

    @torch.no_grad()
    def _ema_update_targets(self) -> None:
        tau = float(self.config.target_ema_tau)
        for target_module, source_module in (
            (self.target_transition, self.transition),
            (self.target_reward_model, self.reward_model),
            (self.target_actor, self.actor),
        ):
            for target, source in zip(
                target_module.parameters(), source_module.parameters()
            ):
                target.mul_(tau).add_(source, alpha=1.0 - tau)

    def train_step(self) -> dict[str, float]:
        """Minimize L = L_WM + λ_act CE(π_φ(h_t), ā_t).

        World-model term:
            L_WM = ||ĥ_{t+1} - sg(h_{t+1})||² + (r̂_{t+1} - r_t)²
        where ĥ_{t+1} = transition(h_t, a_t), h_{t+1} = repr(o_{t+1}, h_t, a_t),
        and r_t is the reward observed after the replayed transition.

        Actor term: ā_t = argmax_a G(h_t, a) from latent imagination (same rollout
        used at act-time); π_φ is trained toward that preferred action — not the
        behavior action stored in replay.
        """
        sequences = self._sample_sequences()
        if not sequences:
            return {}

        obs = torch.as_tensor(
            np.stack([[item.obs for item in sequence] for sequence in sequences]),
            dtype=torch.float32,
            device=self.device,
        )
        next_obs = torch.as_tensor(
            np.stack(
                [[item.next_obs for item in sequence] for sequence in sequences]
            ),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            [[item.action for item in sequence] for sequence in sequences],
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.as_tensor(
            [[item.reward for item in sequence] for sequence in sequences],
            dtype=torch.float32,
            device=self.device,
        )

        batch_size, sequence_length, _ = obs.shape
        burn_in = min(int(self.config.burn_in_steps), sequence_length - 1)
        h0 = torch.zeros(
            batch_size, self.config.latent_dim, device=self.device
        )
        a0 = torch.zeros(batch_size, ACTION_DIM, device=self.device)
        h = self.repr(obs[:, 0], h0, a0)
        posterior_states = [h]
        for step in range(sequence_length):
            action = F.one_hot(actions[:, step], ACTION_DIM).float()
            h = self.repr(next_obs[:, step], h, action)
            if step == burn_in - 1:
                # Burn in recurrent context without backpropagating through it.
                h = h.detach()
            posterior_states.append(h)

        weights = tuple(float(x) for x in self.config.multi_step_weights)
        dyn_terms: list[torch.Tensor] = []
        rew_terms: list[torch.Tensor] = []
        term_weights: list[float] = []
        for start in range(burn_in, sequence_length):
            h_roll = posterior_states[start]
            for offset, weight in enumerate(weights):
                index = start + offset
                if index >= sequence_length:
                    break
                action = F.one_hot(actions[:, index], ACTION_DIM).float()
                h_roll = self.transition(h_roll, action)
                target = posterior_states[index + 1].detach()
                dyn_terms.append(F.mse_loss(h_roll, target) * weight)
                # Imagination consumes transition-prior latents, so train the
                # reward head on that same latent distribution.
                reward_prediction = self.reward_model(h_roll)
                rew_terms.append(
                    F.mse_loss(reward_prediction, rewards[:, index]) * weight
                )
                term_weights.append(weight)

        normalizer = max(sum(term_weights), 1e-8)
        dyn_loss = torch.stack(dyn_terms).sum() / normalizer
        rew_loss = torch.stack(rew_terms).sum() / normalizer
        world_model_loss = dyn_loss + rew_loss

        self.world_model_opt.zero_grad()
        world_model_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.repr.parameters())
            + list(self.transition.parameters())
            + list(self.reward_model.parameters()),
            1.0,
        )
        self.world_model_opt.step()

        actor_updated = len(self.replay) >= int(self.config.world_model_warmup)
        actor_loss_value = 0.0
        bar_a_match = 0.0
        if actor_updated:
            actor_states = torch.cat(
                [state.detach() for state in posterior_states[burn_in:-1]],
                dim=0,
            )
            replay_actions = actions[:, burn_in:].transpose(0, 1).reshape(-1)
            bar_a = self.preferred_action_from_imagination(
                actor_states, use_target=True
            )
            logits = self.actor(actor_states)
            actor_loss = float(self.config.lambda_act) * F.cross_entropy(
                logits, bar_a
            )
            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()
            actor_loss_value = float(actor_loss.item())
            bar_a_match = float(
                (bar_a == replay_actions).float().mean().item()
            )

        self._ema_update_targets()
        total_loss = float(world_model_loss.item()) + actor_loss_value
        return {
            "loss": total_loss,
            "dyn_loss": float(dyn_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "actor_loss": actor_loss_value,
            "bar_a_match_replay": bar_a_match,
            "actor_updated": float(actor_updated),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "repr": self.repr.state_dict(),
                "transition": self.transition.state_dict(),
                "reward_model": self.reward_model.state_dict(),
                "actor": self.actor.state_dict(),
                "target_transition": self.target_transition.state_dict(),
                "target_reward_model": self.target_reward_model.state_dict(),
                "target_actor": self.target_actor.state_dict(),
                "world_model_opt": self.world_model_opt.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "steps": self.steps,
                "episode_id": self.episode_id,
                "epsilon": self.epsilon,
                "obs_dim": self.obs_dim,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if int(ckpt.get("obs_dim", self.obs_dim)) != self.obs_dim:
            raise ValueError(f"obs_dim mismatch: ckpt={ckpt.get('obs_dim')} current={self.obs_dim}")
        self.repr.load_state_dict(ckpt["repr"])
        _load_module_state(self.transition, ckpt["transition"])
        _load_module_state(self.reward_model, ckpt["reward_model"])
        self.actor.load_state_dict(ckpt["actor"])
        _load_module_state(
            self.target_transition,
            ckpt.get("target_transition", ckpt["transition"]),
        )
        _load_module_state(
            self.target_reward_model,
            ckpt.get("target_reward_model", ckpt["reward_model"]),
        )
        if bool(self.config.lipschitz_world_model):
            warmup_spectral_norm(self.transition)
            warmup_spectral_norm(self.reward_model)
            warmup_spectral_norm(self.target_transition)
            warmup_spectral_norm(self.target_reward_model)
        self.target_actor.load_state_dict(
            ckpt.get("target_actor", ckpt["actor"])
        )
        if "world_model_opt" in ckpt:
            self.world_model_opt.load_state_dict(ckpt["world_model_opt"])
        if "actor_opt" in ckpt:
            self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.steps = int(ckpt.get("steps", 0))
        self.episode_id = int(ckpt.get("episode_id", 0))
        self.epsilon = float(ckpt.get("epsilon", self.epsilon))
