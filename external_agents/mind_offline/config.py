"""Hyperparameters for offline MIND training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from telemetry.schemas.config import PROJECT_ROOT, get_settings


@dataclass
class MindOfflineConfig:
    """Defaults aligned with the MIND paper (Section IV)."""

    state_dim: int = 32
    latent_dim: int = 64
    action_dim: int = 3
    gamma: float = 0.95
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 50
    tau: float = 0.01
    validation_fraction: float = 0.1
    rho: float = 0.1
    lambda_rob: float = 1.0
    lambda_lip: float = 0.01
    wasserstein_pgd_steps: int = 5
    wasserstein_pgd_step_size: float = 0.25
    wasserstein_mc_samples: int = 4
    entropy_temperature: float = 1.0
    confidence_min: float = 0.35
    entropy_max: float = 1.2
    device: str = "cpu"
    seed: int = 42
    generate_plots: bool = True
    dataset_path: Path | None = None
    output_dir: Path = field(
        default_factory=lambda: get_settings().data_dir / "logs" / "agents" / "mind_offline"
    )

    def resolve_dataset(self) -> Path:
        if self.dataset_path is not None:
            return self.dataset_path
        return PROJECT_ROOT / "external_agents" / "mind_offline" / "repurposed_balanced_transitions.csv"

    def resolve_output_dir(self) -> Path:
        path = self.output_dir
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path
