"""Load offline transition datasets for MIND training."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from storage.offline_export import OFFLINE_STATE_DIM, prepare_offline_transitions


@dataclass
class TransitionBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray


@dataclass
class OfflineDataset:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray
    state_dim: int

    def __len__(self) -> int:
        return int(self.states.shape[0])

    def sample(self, batch_size: int) -> TransitionBatch:
        indices = np.random.choice(len(self), size=batch_size, replace=len(self) < batch_size)
        return TransitionBatch(
            states=self.states[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_states=self.next_states[indices],
            dones=self.dones[indices],
        )


def _rows_from_csv(path: Path, state_dim: int) -> OfflineDataset:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in dataset: {path}")

    states: list[list[float]] = []
    next_states: list[list[float]] = []
    actions: list[int] = []
    rewards: list[float] = []
    dones: list[float] = []

    for row in rows:
        states.append([float(row.get(f"state_{idx}", 0.0)) for idx in range(state_dim)])
        next_states.append([float(row.get(f"next_state_{idx}", 0.0)) for idx in range(state_dim)])
        actions.append(int(float(row.get("action_idx", 1))))
        rewards.append(float(row.get("reward", 0.0)))
        done_raw = str(row.get("done", "False")).lower()
        dones.append(1.0 if done_raw in {"true", "1", "yes"} else 0.0)

    return OfflineDataset(
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float32),
        next_states=np.asarray(next_states, dtype=np.float32),
        dones=np.asarray(dones, dtype=np.float32),
        state_dim=state_dim,
    )


def load_offline_dataset(
    path: Path | None = None,
    *,
    state_dim: int = OFFLINE_STATE_DIM,
    include_dry_run: bool = True,
) -> OfflineDataset:
    """Load transitions from CSV or rebuild from controller logs."""
    if path is not None and path.exists():
        return _rows_from_csv(path, state_dim)

    prepared = prepare_offline_transitions(include_dry_run=include_dry_run, state_dim=state_dim)
    transitions = prepared["transitions"]
    if not transitions:
        raise FileNotFoundError(
            "No offline transitions found. Export from Datasets tab or pass --dataset PATH."
        )

    states = []
    next_states = []
    actions = []
    rewards = []
    dones = []
    for row in transitions:
        states.append([float(row[f"state_{idx}"]) for idx in range(state_dim)])
        next_states.append([float(row[f"next_state_{idx}"]) for idx in range(state_dim)])
        actions.append(int(row["action_idx"]))
        rewards.append(float(row["reward"]))
        dones.append(1.0 if row.get("done") else 0.0)

    return OfflineDataset(
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float32),
        next_states=np.asarray(next_states, dtype=np.float32),
        dones=np.asarray(dones, dtype=np.float32),
        state_dim=state_dim,
    )


def train_validation_split(
    dataset: OfflineDataset,
    validation_fraction: float,
    *,
    seed: int = 42,
) -> tuple[OfflineDataset, OfflineDataset]:
    count = len(dataset)
    if count < 2:
        return dataset, dataset

    indices = list(range(count))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = max(1, int(count * validation_fraction))
    val_idx = set(indices[:val_size])

    def _subset(selected: list[int]) -> OfflineDataset:
        return OfflineDataset(
            states=dataset.states[selected],
            actions=dataset.actions[selected],
            rewards=dataset.rewards[selected],
            next_states=dataset.next_states[selected],
            dones=dataset.dones[selected],
            state_dim=dataset.state_dim,
        )

    train_indices = [idx for idx in indices if idx not in val_idx]
    val_indices = [idx for idx in indices if idx in val_idx]
    return _subset(train_indices), _subset(val_indices)
