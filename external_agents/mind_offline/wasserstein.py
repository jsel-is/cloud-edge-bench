"""Wasserstein ambiguity set in latent space: Δ_ρ(z) = {δ : ||δ||₂ ≤ ρ}.

For empirical nominal states, the tractable W₁ ball under Euclidean ground
metric on z reduces to norm-bounded perturbations. Robust training uses the
worst-case Q error over that ball (inner max in Eq. 9).
"""

from __future__ import annotations

import torch

from external_agents.mind_offline.model import MindOfflineModel


def project_l2_ball(delta: torch.Tensor, rho: float) -> torch.Tensor:
    """Project each row of delta onto the L2 ball of radius rho."""
    norms = delta.norm(dim=1, keepdim=True).clamp_min(1e-12)
    scale = torch.where(norms > rho, rho / norms, torch.ones_like(norms))
    return delta * scale


def sample_uniform_l2_ball(
    shape: tuple[int, ...],
    rho: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Uniform samples from {δ : ||δ||₂ ≤ ρ} (surface + interior)."""
    direction = torch.randn(shape, device=device, dtype=dtype)
    direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-12)
    # Uniform radius in ball: r = ρ * U^{1/m}
    dim = shape[-1]
    radius = rho * torch.rand(shape[0], 1, device=device, dtype=dtype).pow(1.0 / dim)
    return direction * radius


def _td_errors_for_latents(
    policy: MindOfflineModel,
    latents: torch.Tensor,
    actions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    q = policy.q_for_latent_actions(latents, actions)
    return (q - targets.detach()).pow(2).squeeze(1)


def pgd_worst_delta(
    policy: MindOfflineModel,
    latent: torch.Tensor,
    actions: torch.Tensor,
    targets: torch.Tensor,
    *,
    rho: float,
    steps: int,
    step_size: float,
) -> torch.Tensor:
    """Projected gradient ascent on δ to approximate max_{||δ||≤ρ} TD error."""
    delta = torch.zeros_like(latent)
    step_scale = step_size * rho

    for _ in range(max(1, steps)):
        delta = delta.detach().requires_grad_(True)
        z_pert = latent.detach() + delta
        error = _td_errors_for_latents(policy, z_pert, actions, targets).sum()
        grad = torch.autograd.grad(error, delta, retain_graph=False, create_graph=False)[0]
        delta = project_l2_ball(delta + step_scale * grad, rho).detach()

    return delta


def worst_case_latent_in_wasserstein_ball(
    policy: MindOfflineModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    targets: torch.Tensor,
    *,
    rho: float,
    pgd_steps: int = 5,
    pgd_step_size: float = 0.25,
    mc_samples: int = 4,
) -> torch.Tensor:
    """
    Approximate argmax_{δ ∈ Δ_ρ(z)} (Q(z+δ,a) - y)² over the Wasserstein ball.

    Combines PGD on the ball boundary with Monte Carlo uniform ball samples,
    then picks the perturbation with largest per-sample TD error.
    """
    latent = policy.encode(states).detach()
    batch_size = latent.shape[0]

    candidates: list[torch.Tensor] = [latent]

    pgd_delta = pgd_worst_delta(
        policy,
        latent,
        actions,
        targets,
        rho=rho,
        steps=pgd_steps,
        step_size=pgd_step_size,
    )
    candidates.append(latent + pgd_delta)

    for _ in range(max(0, mc_samples)):
        noise = sample_uniform_l2_ball(
            (batch_size, latent.shape[1]),
            rho,
            latent.device,
            latent.dtype,
        )
        candidates.append(latent + noise)

    stacked = torch.stack(candidates, dim=1)
    errors = torch.zeros(batch_size, len(candidates), device=latent.device)
    for idx in range(len(candidates)):
        errors[:, idx] = _td_errors_for_latents(policy, stacked[:, idx, :], actions, targets)

    worst_idx = errors.argmax(dim=1)
    batch_idx = torch.arange(batch_size, device=latent.device)
    return stacked[batch_idx, worst_idx, :].detach()


def verify_in_ball(z_center: torch.Tensor, z_perturbed: torch.Tensor, rho: float) -> torch.Tensor:
    """Return per-row boolean: ||z_perturbed - z_center||₂ ≤ ρ."""
    delta = z_perturbed - z_center
    return delta.norm(dim=1) <= rho + 1e-5
