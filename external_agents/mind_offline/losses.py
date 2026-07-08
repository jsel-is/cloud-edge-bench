"""MIND offline losses: nominal TD, Wasserstein-ball robust TD, Lipschitz reg."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from external_agents.mind_offline.model import MindOfflineModel
from external_agents.mind_offline.wasserstein import worst_case_latent_in_wasserstein_ball


def double_q_targets(
    policy: MindOfflineModel,
    target: MindOfflineModel,
    next_states: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
) -> torch.Tensor:
    with torch.no_grad():
        next_q_policy = policy.q_values(next_states)
        next_actions = next_q_policy.argmax(dim=1, keepdim=True)
        next_q_target = target.q_values(next_states).gather(1, next_actions)
        return rewards + gamma * next_q_target * (1.0 - dones)


def nominal_td_loss(
    policy: MindOfflineModel,
    target: MindOfflineModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
) -> torch.Tensor:
    targets = double_q_targets(policy, target, next_states, rewards, dones, gamma=gamma)
    q_nominal = policy.q_for_actions(states, actions)
    return F.mse_loss(q_nominal, targets)


def lipschitz_penalty(
    policy: MindOfflineModel,
    states: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """Eq. 29: penalize ||∇_z Q(z, a)||^2."""
    latent = policy.encode(states).requires_grad_(True)
    q = policy.q_for_latent_actions(latent, actions).sum()
    grad = torch.autograd.grad(q, latent, create_graph=True)[0]
    return grad.pow(2).sum(dim=1).mean()


def wasserstein_robust_td_loss(
    policy: MindOfflineModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    targets: torch.Tensor,
    *,
    rho: float,
    pgd_steps: int,
    pgd_step_size: float,
    mc_samples: int,
) -> torch.Tensor:
    """Eq. 28: TD loss at worst-case z in the Wasserstein ball Δ_ρ(z)."""
    z_worst = worst_case_latent_in_wasserstein_ball(
        policy,
        states,
        actions,
        targets,
        rho=rho,
        pgd_steps=pgd_steps,
        pgd_step_size=pgd_step_size,
        mc_samples=mc_samples,
    )
    q_rob = policy.q_for_latent_actions(z_worst, actions)
    return F.mse_loss(q_rob, targets)


def mind_offline_losses(
    policy: MindOfflineModel,
    target: MindOfflineModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    dones: torch.Tensor,
    *,
    gamma: float,
    rho: float,
    lambda_rob: float,
    lambda_lip: float,
    pgd_steps: int = 5,
    pgd_step_size: float = 0.25,
    mc_samples: int = 4,
) -> dict[str, torch.Tensor]:
    targets = double_q_targets(policy, target, next_states, rewards, dones, gamma=gamma)

    q_nominal = policy.q_for_actions(states, actions)
    loss_td = F.mse_loss(q_nominal, targets)

    loss_rob = wasserstein_robust_td_loss(
        policy,
        states,
        actions,
        targets,
        rho=rho,
        pgd_steps=pgd_steps,
        pgd_step_size=pgd_step_size,
        mc_samples=mc_samples,
    )

    loss_lip = lipschitz_penalty(policy, states, actions)

    total = loss_td + lambda_rob * loss_rob + lambda_lip * loss_lip
    return {
        "total": total,
        "td": loss_td,
        "rob": loss_rob,
        "lip": loss_lip,
    }


def policy_distribution(q_values: torch.Tensor, temperature: float) -> torch.Tensor:
    """Softmax policy over Q-values (Eq. 31)."""
    scaled = q_values / max(temperature, 1e-6)
    return torch.softmax(scaled, dim=1)


def policy_entropy(probs: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log(probs.clamp_min(1e-8))
    return -(probs * log_probs).sum(dim=1)


def policy_confidence(probs: torch.Tensor) -> torch.Tensor:
    return probs.max(dim=1).values
