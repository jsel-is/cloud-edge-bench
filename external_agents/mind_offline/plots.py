"""Journal-style figures for offline MIND training."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from external_agents.mind_offline.config import MindOfflineConfig
from external_agents.mind_offline.dataset import OfflineDataset
from external_agents.mind_offline.losses import double_q_targets, mind_offline_losses
from external_agents.mind_offline.model import MindOfflineModel
from external_agents.mind_offline.wasserstein import (
    worst_case_latent_in_wasserstein_ball,
)

ACTION_LABELS = ("scale_down", "maintain", "scale_up")


def _import_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _apply_journal_style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "figure.figsize": (6.5, 4.0),
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def _save_figure(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt = _import_matplotlib()
    plt.close(fig)
    return str(path)


def _read_csv_metadata(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_training_curves(history: list[dict[str, float]], output_dir: Path) -> list[str]:
    plt = _import_matplotlib()
    _apply_journal_style(plt)

    epochs = [int(row["epoch"]) for row in history]
    panels = [
        ("total", "Total objective"),
        ("td", "Nominal TD"),
        ("rob", "Wasserstein robust TD"),
        ("lip", "Lipschitz penalty"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    axes_flat = axes.flatten()

    for ax, (key, title) in zip(axes_flat, panels, strict=True):
        train_key = f"train_{key}"
        val_key = f"val_{key}"
        ax.plot(epochs, [row[train_key] for row in history], "o-", label="Train", linewidth=1.5)
        if val_key in history[0]:
            ax.plot(epochs, [row.get(val_key, np.nan) for row in history], "s--", label="Val", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(title)
        ax.legend()

    fig.suptitle("Offline MIND training convergence", y=1.02)
    return [_save_figure(fig, output_dir / "fig01_training_losses.png")]


def plot_dataset_composition(dataset_path: Path, output_dir: Path) -> list[str]:
    plt = _import_matplotlib()
    _apply_journal_style(plt)
    rows = _read_csv_metadata(dataset_path)
    if not rows:
        return []

    actions = [row.get("action", "maintain") for row in rows]
    phases = [row.get("phase_label") or "unknown" for row in rows]
    rewards = [float(row.get("reward", 0) or 0) for row in rows]
    buckets = [row.get("reward_bucket") or "unlabeled" for row in rows]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))

    action_counts = {label: actions.count(label) for label in ACTION_LABELS}
    axes[0].bar(action_counts.keys(), action_counts.values(), color=["#c44e52", "#4c72b0", "#55a868"])
    axes[0].set_title("Action balance")
    axes[0].set_ylabel("Count")

    phase_unique, phase_counts = np.unique(phases, return_counts=True)
    order = np.argsort(phase_counts)[::-1]
    axes[1].barh(phase_unique[order], phase_counts[order], color="#8172b2")
    axes[1].set_title("Scenario phases")
    axes[1].set_xlabel("Count")

    bucket_unique, bucket_counts = np.unique(buckets, return_counts=True)
    axes[2].bar(bucket_unique, bucket_counts, color=["#55a868", "#ccb974", "#c44e52"][: len(bucket_unique)])
    axes[2].set_title("Reward buckets")
    axes[2].set_ylabel("Count")

    fig.suptitle("Offline dataset composition", y=1.05)
    path1 = _save_figure(fig, output_dir / "fig02_dataset_composition.png")

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.hist(rewards, bins=24, color="#4c72b0", edgecolor="white", alpha=0.85)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax2.set_xlabel("Transition reward")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Reward distribution")
    path2 = _save_figure(fig2, output_dir / "fig03_reward_distribution.png")

    return [path1, path2]


def _batch_from_dataset(dataset: OfflineDataset, device: torch.device, limit: int = 128) -> dict[str, torch.Tensor]:
    count = min(limit, len(dataset))
    indices = np.arange(count)
    return {
        "states": torch.tensor(dataset.states[indices], dtype=torch.float32, device=device),
        "actions": torch.tensor(dataset.actions[indices], dtype=torch.long, device=device),
        "rewards": torch.tensor(dataset.rewards[indices], dtype=torch.float32, device=device).unsqueeze(1),
        "next_states": torch.tensor(dataset.next_states[indices], dtype=torch.float32, device=device),
        "dones": torch.tensor(dataset.dones[indices], dtype=torch.float32, device=device).unsqueeze(1),
    }


def plot_wasserstein_ball(
    policy: MindOfflineModel,
    dataset: OfflineDataset,
    config: MindOfflineConfig,
    output_dir: Path,
) -> list[str]:
    plt = _import_matplotlib()
    _apply_journal_style(plt)
    device = torch.device(config.device)
    policy.eval()

    batch = _batch_from_dataset(dataset, device, limit=min(96, len(dataset)))
    with torch.no_grad():
        z_nominal = policy.encode(batch["states"]).cpu().numpy()
    targets = double_q_targets(
        policy,
        policy,
        batch["next_states"],
        batch["rewards"],
        batch["dones"],
        gamma=config.gamma,
    )
    z_worst = worst_case_latent_in_wasserstein_ball(
        policy,
        batch["states"],
        batch["actions"],
        targets,
        rho=config.rho,
        pgd_steps=config.wasserstein_pgd_steps,
        pgd_step_size=config.wasserstein_pgd_step_size,
        mc_samples=config.wasserstein_mc_samples,
    ).cpu().numpy()

    combined = np.vstack([z_nominal, z_worst])
    combined_centered = combined - combined.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(combined_centered, full_matrices=False)
    basis = vt[:2].T
    z2 = z_nominal @ basis
    zw2 = z_worst @ basis
    delta2 = zw2 - z2
    norms = np.linalg.norm(z_worst - z_nominal, axis=1)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(z2[:, 0], z2[:, 1], s=18, alpha=0.65, label="Nominal $z_t$", c="#4c72b0")
    ax.scatter(zw2[:, 0], zw2[:, 1], s=18, alpha=0.65, label="Worst-case $z_t^{adv}$", c="#c44e52")
    for idx in range(min(30, len(z2))):
        ax.arrow(
            z2[idx, 0],
            z2[idx, 1],
            delta2[idx, 0],
            delta2[idx, 1],
            width=0.001,
            head_width=0.04,
            length_includes_head=True,
            alpha=0.35,
            color="#555555",
        )

    mean_z = z2.mean(axis=0)
    circle = plt.Circle((mean_z[0], mean_z[1]), config.rho, fill=False, linestyle="--", color="black", label=f"$\\rho$={config.rho}")
    ax.add_patch(circle)
    ax.set_xlabel("Latent PC 1")
    ax.set_ylabel("Latent PC 2")
    ax.set_title("Wasserstein ball in latent space (PCA projection)")
    ax.legend(loc="best")
    ax.text(
        0.02,
        0.98,
        f"Mean perturbation norm: {norms.mean():.3f}\nMax: {norms.max():.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    return [_save_figure(fig, output_dir / "fig04_wasserstein_ball.png")]


def plot_lipschitz_analysis(
    policy: MindOfflineModel,
    dataset: OfflineDataset,
    config: MindOfflineConfig,
    history: list[dict[str, float]],
    output_dir: Path,
) -> list[str]:
    plt = _import_matplotlib()
    _apply_journal_style(plt)
    device = torch.device(config.device)
    policy.eval()

    batch = _batch_from_dataset(dataset, device, limit=min(128, len(dataset)))
    grad_norms: list[float] = []
    for idx in range(batch["states"].shape[0]):
        state = batch["states"][idx : idx + 1]
        action = batch["actions"][idx : idx + 1]
        latent = policy.encode(state).requires_grad_(True)
        q = policy.q_for_latent_actions(latent, action)
        grad = torch.autograd.grad(q.sum(), latent, retain_graph=False, create_graph=False)[0]
        grad_norms.append(float(grad.norm().item()))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].hist(grad_norms, bins=20, color="#55a868", edgecolor="white", alpha=0.9)
    axes[0].set_xlabel(r"$||\nabla_z Q(z,a)||_2$")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Lipschitz proxy at convergence")

    if history and "train_lip" in history[0]:
        epochs = [int(row["epoch"]) for row in history]
        axes[1].plot(epochs, [row["train_lip"] for row in history], "o-", label="Train Lipschitz term")
        if "val_lip" in history[0]:
            axes[1].plot(epochs, [row.get("val_lip", np.nan) for row in history], "s--", label="Val Lipschitz term")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Penalty value")
        axes[1].set_title("Lipschitz regularization over training")
        axes[1].legend()

    fig.suptitle("Lipschitz smoothness analysis", y=1.03)
    return [_save_figure(fig, output_dir / "fig05_lipschitz_analysis.png")]


def plot_robustness_gap(
    policy: MindOfflineModel,
    dataset: OfflineDataset,
    config: MindOfflineConfig,
    output_dir: Path,
) -> list[str]:
    plt = _import_matplotlib()
    _apply_journal_style(plt)
    device = torch.device(config.device)
    policy.eval()

    batch = _batch_from_dataset(dataset, device, limit=min(128, len(dataset)))
    targets = double_q_targets(
        policy,
        policy,
        batch["next_states"],
        batch["rewards"],
        batch["dones"],
        gamma=config.gamma,
    )
    with torch.no_grad():
        q_nom = policy.q_for_actions(batch["states"], batch["actions"]).squeeze(1).cpu().numpy()
    z_worst = worst_case_latent_in_wasserstein_ball(
        policy,
        batch["states"],
        batch["actions"],
        targets,
        rho=config.rho,
        pgd_steps=config.wasserstein_pgd_steps,
        pgd_step_size=config.wasserstein_pgd_step_size,
        mc_samples=config.wasserstein_mc_samples,
    )
    with torch.no_grad():
        q_rob = policy.q_for_latent_actions(z_worst, batch["actions"]).squeeze(1).cpu().numpy()
    targets_np = targets.squeeze(1).cpu().numpy()

    err_nom = (q_nom - targets_np) ** 2
    err_rob = (q_rob - targets_np) ** 2

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(err_nom, err_rob, alpha=0.65, s=20, c="#4c72b0")
    upper = max(err_nom.max(), err_rob.max()) * 1.05
    ax.plot([0, upper], [0, upper], "k--", linewidth=1, label="Nominal = robust")
    ax.set_xlabel("Nominal squared TD error")
    ax.set_ylabel("Worst-case ball squared TD error")
    ax.set_title(r"Robustness gap inside $\Delta_\rho(z)$")
    ax.legend()
    gap = float(np.mean(err_rob - err_nom))
    ax.text(
        0.03,
        0.97,
        f"Mean gap: {gap:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    return [_save_figure(fig, output_dir / "fig06_robustness_gap.png")]


def plot_rho_sensitivity(
    policy: MindOfflineModel,
    dataset: OfflineDataset,
    config: MindOfflineConfig,
    output_dir: Path,
) -> list[str]:
    plt = _import_matplotlib()
    _apply_journal_style(plt)
    device = torch.device(config.device)
    policy.eval()

    rhos = np.linspace(0.02, max(config.rho * 2, 0.2), 8)
    batch = _batch_from_dataset(dataset, device, limit=min(64, len(dataset)))
    targets = double_q_targets(
        policy,
        policy,
        batch["next_states"],
        batch["rewards"],
        batch["dones"],
        gamma=config.gamma,
    )
    mean_rob_errors: list[float] = []
    mean_nom_errors: list[float] = []

    with torch.no_grad():
        q_nom = policy.q_for_actions(batch["states"], batch["actions"])
        mean_nom_errors.append(float(((q_nom - targets) ** 2).mean().item()))

    for rho in rhos:
        z_worst = worst_case_latent_in_wasserstein_ball(
            policy,
            batch["states"],
            batch["actions"],
            targets,
            rho=float(rho),
            pgd_steps=config.wasserstein_pgd_steps,
            pgd_step_size=config.wasserstein_pgd_step_size,
            mc_samples=config.wasserstein_mc_samples,
        )
        with torch.no_grad():
            q_rob = policy.q_for_latent_actions(z_worst, batch["actions"])
            mean_rob_errors.append(float(((q_rob - targets) ** 2).mean().item()))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rhos, mean_rob_errors, "o-", color="#c44e52", label="Worst-case robust TD error")
    ax.axhline(mean_nom_errors[0], color="#4c72b0", linestyle="--", label="Nominal TD error")
    ax.axvline(config.rho, color="black", linestyle=":", label=f"Training $\\rho$={config.rho}")
    ax.set_xlabel("Ambiguity radius $\\rho$")
    ax.set_ylabel("Mean squared TD error")
    ax.set_title("Sensitivity to Wasserstein ball radius")
    ax.legend()
    return [_save_figure(fig, output_dir / "fig07_rho_sensitivity.png")]


def generate_all_figures(
    policy: MindOfflineModel,
    dataset: OfflineDataset,
    config: MindOfflineConfig,
    history: list[dict[str, float]],
    *,
    dataset_path: Path,
    output_dir: Path | None = None,
) -> list[str]:
    figures_dir = output_dir or (config.resolve_output_dir() / "figures")
    paths: list[str] = []
    paths.extend(plot_training_curves(history, figures_dir))
    paths.extend(plot_dataset_composition(dataset_path, figures_dir))
    paths.extend(plot_wasserstein_ball(policy, dataset, config, figures_dir))
    paths.extend(plot_lipschitz_analysis(policy, dataset, config, history, figures_dir))
    paths.extend(plot_robustness_gap(policy, dataset, config, figures_dir))
    paths.extend(plot_rho_sensitivity(policy, dataset, config, figures_dir))
    return paths


def evaluate_full_losses(
    policy: MindOfflineModel,
    target: MindOfflineModel,
    batch: dict[str, torch.Tensor],
    config: MindOfflineConfig,
) -> dict[str, float]:
    policy.eval()
    with torch.enable_grad():
        losses = mind_offline_losses(
            policy,
            target,
            batch["states"],
            batch["actions"],
            batch["rewards"],
            batch["next_states"],
            batch["dones"],
            gamma=config.gamma,
            rho=config.rho,
            lambda_rob=config.lambda_rob,
            lambda_lip=config.lambda_lip,
            pgd_steps=config.wasserstein_pgd_steps,
            pgd_step_size=config.wasserstein_pgd_step_size,
            mc_samples=config.wasserstein_mc_samples,
        )
    return {key: float(value.item()) for key, value in losses.items()}
