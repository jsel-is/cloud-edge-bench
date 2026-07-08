"""Tests for offline MIND trainer."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from external_agents.mind_offline.config import MindOfflineConfig
from external_agents.mind_offline.dataset import (
    OfflineDataset,
    load_offline_dataset,
    train_validation_split,
)
from external_agents.mind_offline.inference import MindOfflinePolicy
from external_agents.mind_offline.losses import mind_offline_losses
from external_agents.mind_offline.model import MindOfflineModel
from external_agents.mind_offline.plots import generate_all_figures
from external_agents.mind_offline.trainer import MindOfflineTrainer
from external_agents.mind_offline.wasserstein import (
    project_l2_ball,
    sample_uniform_l2_ball,
    verify_in_ball,
    worst_case_latent_in_wasserstein_ball,
)
from storage.offline_export import OFFLINE_STATE_DIM
from telemetry.schemas.config import PROJECT_ROOT


def _write_transitions_csv(path: Path, count: int = 80, state_dim: int = OFFLINE_STATE_DIM) -> None:
    fieldnames = (
        ["transition_id", "action_idx", "reward", "done"]
        + [f"state_{idx}" for idx in range(state_dim)]
        + [f"next_state_{idx}" for idx in range(state_dim)]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(count):
            row = {
                "transition_id": str(idx),
                "action_idx": str(idx % 3),
                "reward": "0.1",
                "done": "False" if idx < count - 1 else "True",
            }
            for dim in range(state_dim):
                row[f"state_{dim}"] = str((idx + dim) * 0.01)
                row[f"next_state_{dim}"] = str((idx + dim + 1) * 0.01)
            writer.writerow(row)


def test_load_offline_dataset_from_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "transitions.csv"
    _write_transitions_csv(csv_path, count=20)
    dataset = load_offline_dataset(csv_path, state_dim=OFFLINE_STATE_DIM)
    assert len(dataset) == 20
    assert dataset.states.shape == (20, OFFLINE_STATE_DIM)


def test_train_validation_split() -> None:
    dataset = OfflineDataset(
        states=np.zeros((10, OFFLINE_STATE_DIM), dtype=np.float32),
        actions=np.zeros(10, dtype=np.int64),
        rewards=np.zeros(10, dtype=np.float32),
        next_states=np.zeros((10, OFFLINE_STATE_DIM), dtype=np.float32),
        dones=np.zeros(10, dtype=np.float32),
        state_dim=OFFLINE_STATE_DIM,
    )
    train, val = train_validation_split(dataset, 0.2, seed=1)
    assert len(train) == 8
    assert len(val) == 2


def test_mind_offline_losses_finite() -> None:
    policy = MindOfflineModel(32, 64, 3)
    target = MindOfflineModel(32, 64, 3)
    states = torch.randn(8, 32)
    actions = torch.randint(0, 3, (8,))
    rewards = torch.randn(8, 1)
    next_states = torch.randn(8, 32)
    dones = torch.zeros(8, 1)
    losses = mind_offline_losses(
        policy,
        target,
        states,
        actions,
        rewards,
        next_states,
        dones,
        gamma=0.95,
        rho=0.1,
        lambda_rob=1.0,
        lambda_lip=0.01,
        pgd_steps=3,
        mc_samples=2,
    )
    assert torch.isfinite(losses["total"])


def test_mind_offline_trainer_runs(tmp_path: Path) -> None:
    csv_path = tmp_path / "transitions.csv"
    _write_transitions_csv(csv_path, count=128)
    config = MindOfflineConfig(
        dataset_path=csv_path,
        output_dir=tmp_path / "out",
        epochs=2,
        batch_size=32,
        device="cpu",
        generate_plots=False,
    )
    trainer = MindOfflineTrainer(config)
    result = trainer.train(load_offline_dataset(csv_path))
    assert Path(result["checkpoint"]).exists()
    assert result["best_epoch"] >= 1


def test_mind_offline_inference(tmp_path: Path) -> None:
    csv_path = tmp_path / "transitions.csv"
    _write_transitions_csv(csv_path, count=128)
    out = tmp_path / "out"
    config = MindOfflineConfig(
        dataset_path=csv_path,
        output_dir=out,
        epochs=2,
        batch_size=32,
        device="cpu",
    )
    trainer = MindOfflineTrainer(config)
    trainer.train(load_offline_dataset(csv_path))
    policy = MindOfflinePolicy.from_checkpoint(out / "checkpoint.pt", device="cpu")
    state = np.zeros(OFFLINE_STATE_DIM, dtype=np.float32)
    decision = policy.act(state)
    assert decision["action"] in {"scale_down", "maintain", "scale_up"}
    assert "confidence" in decision


def test_l2_ball_projection() -> None:
    delta = torch.tensor([[3.0, 4.0], [0.1, 0.1]])
    projected = project_l2_ball(delta, rho=1.0)
    norms = projected.norm(dim=1)
    assert torch.all(norms <= 1.0 + 1e-5)


def test_uniform_ball_samples_inside_radius() -> None:
    samples = sample_uniform_l2_ball((100, 16), rho=0.5, device=torch.device("cpu"))
    norms = samples.norm(dim=1)
    assert torch.all(norms <= 0.5 + 1e-5)


def test_worst_case_latent_stays_in_wasserstein_ball() -> None:
    policy = MindOfflineModel(32, 64, 3)
    states = torch.randn(8, 32)
    actions = torch.randint(0, 3, (8,))
    targets = torch.randn(8, 1)
    rho = 0.2

    z_center = policy.encode(states).detach()
    z_worst = worst_case_latent_in_wasserstein_ball(
        policy,
        states,
        actions,
        targets,
        rho=rho,
        pgd_steps=4,
        mc_samples=3,
    )
    assert torch.all(verify_in_ball(z_center, z_worst, rho))


def test_default_dataset_is_repurposed_balanced() -> None:
    config = MindOfflineConfig()
    expected = PROJECT_ROOT / "external_agents" / "mind_offline" / "repurposed_balanced_transitions.csv"
    assert config.resolve_dataset() == expected
    assert expected.exists()


def test_generate_training_figures(tmp_path: Path) -> None:
    csv_path = tmp_path / "transitions.csv"
    _write_transitions_csv(csv_path, count=128)
    dataset = load_offline_dataset(csv_path)
    config = MindOfflineConfig(
        dataset_path=csv_path,
        output_dir=tmp_path / "out",
        epochs=2,
        batch_size=32,
        device="cpu",
        generate_plots=True,
    )
    trainer = MindOfflineTrainer(config)
    trainer.train(dataset)
    figure_paths = generate_all_figures(
        trainer.policy,
        dataset,
        config,
        trainer.history,
        dataset_path=csv_path,
    )
    assert len(figure_paths) >= 6
    for path in figure_paths:
        assert Path(path).exists()
