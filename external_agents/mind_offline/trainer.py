"""Offline MIND training loop."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import optim

from common.logging import get_logger
from external_agents.mind_offline.config import MindOfflineConfig
from external_agents.mind_offline.dataset import (
    OfflineDataset,
    load_offline_dataset,
    train_validation_split,
)
from external_agents.mind_offline.losses import mind_offline_losses
from external_agents.mind_offline.model import MindOfflineModel
from external_agents.mind_offline.plots import evaluate_full_losses, generate_all_figures

logger = get_logger(__name__)


def _dataset_slug(dataset_path: Path) -> str:
    name = dataset_path.stem
    if name == "repurposed_balanced_transitions":
        return "repurposed_balanced"
    if name == "transitions_latest":
        return "transitions_latest"
    return name


def _load_existing_runs(meta_path: Path) -> dict[str, dict[str, Any]]:
    if not meta_path.exists():
        return {}
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if isinstance(payload.get("runs"), dict):
        return payload["runs"]
    if payload.get("algorithm") == "mind_offline":
        raw_path = payload.get("dataset_path")
        if raw_path:
            slug = _dataset_slug(Path(str(raw_path)))
        elif payload.get("config", {}).get("dataset_path"):
            slug = _dataset_slug(Path(str(payload["config"]["dataset_path"])))
        else:
            slug = "repurposed_balanced"
        return {slug: payload}
    return {}


def _persist_training_meta(meta_path: Path, slug: str, run_meta: dict[str, Any]) -> None:
    runs = _load_existing_runs(meta_path)
    runs[slug] = run_meta
    payload = {
        "algorithm": "mind_offline",
        "updated_at": int(time.time()),
        "runs": runs,
        "comparison": {
            name: {
                "dataset_path": run.get("dataset_path"),
                "transitions": run.get("transitions"),
                "best_epoch": run.get("best_epoch"),
                "best_val_total": run.get("best_val_total"),
                "trained_at": run.get("trained_at"),
            }
            for name, run in runs.items()
        },
    }
    meta_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


class MindOfflineTrainer:
    def __init__(self, config: MindOfflineConfig | None = None) -> None:
        self.config = config or MindOfflineConfig()
        self.device = torch.device(self.config.device)
        self.policy: MindOfflineModel | None = None
        self.target: MindOfflineModel | None = None
        self.optimizer: optim.Adam | None = None
        self.history: list[dict[str, float]] = []

    def _set_seed(self) -> None:
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

    def _build_models(self) -> None:
        cfg = self.config
        self.policy = MindOfflineModel(
            cfg.state_dim, cfg.latent_dim, cfg.action_dim
        ).to(self.device)
        self.target = copy.deepcopy(self.policy).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=cfg.lr)

    def _soft_update_target(self) -> None:
        assert self.policy is not None and self.target is not None
        for target_param, policy_param in zip(
            self.target.parameters(),
            self.policy.parameters(),
            strict=True,
        ):
            target_param.data.copy_(
                self.config.tau * policy_param.data + (1.0 - self.config.tau) * target_param.data
            )

    def _batch_tensors(self, dataset: OfflineDataset, batch_size: int) -> dict[str, torch.Tensor]:
        batch = dataset.sample(batch_size)
        rewards_t = torch.tensor(batch.rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(batch.dones, dtype=torch.float32, device=self.device)
        return {
            "states": torch.tensor(batch.states, dtype=torch.float32, device=self.device),
            "actions": torch.tensor(batch.actions, dtype=torch.long, device=self.device),
            "rewards": rewards_t.unsqueeze(1),
            "next_states": torch.tensor(batch.next_states, dtype=torch.float32, device=self.device),
            "dones": dones_t.unsqueeze(1),
        }

    def _evaluate(self, dataset: OfflineDataset) -> dict[str, float]:
        assert self.policy is not None and self.target is not None
        batches = max(1, len(dataset) // self.config.batch_size)
        totals = {"total": 0.0, "td": 0.0, "rob": 0.0, "lip": 0.0}

        for _ in range(batches):
            batch = self._batch_tensors(dataset, self.config.batch_size)
            losses = evaluate_full_losses(self.policy, self.target, batch, self.config)
            for key in totals:
                totals[key] += losses[key]

        return {key: value / batches for key, value in totals.items()}

    def train(self, dataset: OfflineDataset | None = None) -> dict[str, Any]:
        self._set_seed()
        cfg = self.config

        if dataset is None:
            dataset = load_offline_dataset(cfg.resolve_dataset(), state_dim=cfg.state_dim)

        train_data, val_data = train_validation_split(
            dataset,
            cfg.validation_fraction,
            seed=cfg.seed,
        )
        if len(train_data) < cfg.batch_size:
            raise ValueError(
                f"Need at least {cfg.batch_size} training transitions, got {len(train_data)}"
            )

        self._build_models()
        assert self.policy is not None and self.target is not None and self.optimizer is not None

        steps_per_epoch = max(1, len(train_data) // cfg.batch_size)
        best_val = float("inf")
        best_epoch = 0
        output_dir = cfg.resolve_output_dir()
        dataset_path = cfg.resolve_dataset()
        dataset_slug = _dataset_slug(dataset_path)
        checkpoint_path = output_dir / f"checkpoint_{dataset_slug}.pt"
        latest_checkpoint_path = output_dir / "checkpoint.pt"

        logger.info(
            "mind_offline_training_start",
            transitions=len(dataset),
            train=len(train_data),
            val=len(val_data),
            epochs=cfg.epochs,
        )

        for epoch in range(1, cfg.epochs + 1):
            self.policy.train()
            epoch_losses = {"total": 0.0, "td": 0.0, "rob": 0.0, "lip": 0.0}

            for _ in range(steps_per_epoch):
                batch = self._batch_tensors(train_data, cfg.batch_size)
                losses = mind_offline_losses(
                    self.policy,
                    self.target,
                    batch["states"],
                    batch["actions"],
                    batch["rewards"],
                    batch["next_states"],
                    batch["dones"],
                    gamma=cfg.gamma,
                    rho=cfg.rho,
                    lambda_rob=cfg.lambda_rob,
                    lambda_lip=cfg.lambda_lip,
                    pgd_steps=cfg.wasserstein_pgd_steps,
                    pgd_step_size=cfg.wasserstein_pgd_step_size,
                    mc_samples=cfg.wasserstein_mc_samples,
                )
                self.optimizer.zero_grad()
                losses["total"].backward()
                self.optimizer.step()
                self._soft_update_target()

                for key in epoch_losses:
                    epoch_losses[key] += float(losses[key].item())

            for key in epoch_losses:
                epoch_losses[key] /= steps_per_epoch

            val_losses = self._evaluate(val_data)
            record = {
                "epoch": float(epoch),
                **{f"train_{key}": value for key, value in epoch_losses.items()},
                **{f"val_{key}": value for key, value in val_losses.items()},
            }
            self.history.append(record)

            logger.info(
                "mind_offline_epoch",
                epoch=epoch,
                train_total=round(epoch_losses["total"], 6),
                val_total=round(val_losses["total"], 6),
            )

            if val_losses["total"] < best_val:
                best_val = val_losses["total"]
                best_epoch = epoch
                self.save_checkpoint(checkpoint_path)

        meta = {
            "algorithm": "mind_offline",
            "dataset_slug": dataset_slug,
            "dataset_path": str(dataset_path),
            "trained_at": int(time.time()),
            "transitions": len(dataset),
            "best_epoch": best_epoch,
            "best_val_total": best_val,
            "checkpoint": str(checkpoint_path),
            "config": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(cfg).items()
            },
            "history": self.history,
        }
        meta_path = output_dir / "training_meta.json"
        _persist_training_meta(meta_path, dataset_slug, meta)
        self.save_checkpoint(latest_checkpoint_path)

        figure_paths: list[str] = []
        if cfg.generate_plots:
            assert self.policy is not None
            figures_dir = output_dir / "figures" / dataset_slug
            figure_paths = generate_all_figures(
                self.policy,
                dataset,
                cfg,
                self.history,
                dataset_path=dataset_path,
                output_dir=figures_dir,
            )
            logger.info(
                "mind_offline_figures_saved",
                count=len(figure_paths),
                dir=str(output_dir / "figures" / dataset_slug),
            )

        return {
            "checkpoint": str(checkpoint_path),
            "meta_path": str(meta_path),
            "transitions": len(dataset),
            "best_epoch": best_epoch,
            "best_val_total": best_val,
            "figures": figure_paths,
        }

    def save_checkpoint(self, path: Path) -> None:
        assert self.policy is not None and self.target is not None and self.optimizer is not None
        cfg = self.config
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": "mind_offline",
                "encoder": self.policy.encoder.state_dict(),
                "policy": self.policy.q_head.state_dict(),
                "target_encoder": self.target.encoder.state_dict(),
                "target": self.target.q_head.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state_dim": cfg.state_dim,
                "latent_dim": cfg.latent_dim,
                "action_dim": cfg.action_dim,
                "config": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in asdict(cfg).items()
                },
            },
            path,
        )

    def load_checkpoint(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        cfg = self.config
        cfg.state_dim = int(checkpoint.get("state_dim", cfg.state_dim))
        cfg.latent_dim = int(checkpoint.get("latent_dim", cfg.latent_dim))
        cfg.action_dim = int(checkpoint.get("action_dim", cfg.action_dim))
        self._build_models()
        assert self.policy is not None and self.target is not None and self.optimizer is not None
        self.policy.encoder.load_state_dict(checkpoint["encoder"])
        self.policy.q_head.load_state_dict(checkpoint["policy"])
        self.target.encoder.load_state_dict(checkpoint.get("target_encoder", checkpoint["encoder"]))
        self.target.q_head.load_state_dict(checkpoint["target"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
