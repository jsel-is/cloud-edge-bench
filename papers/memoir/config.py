"""Configuration for the MEMOIR hierarchical orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MemoirConfig:
    """Hyperparameters aligned with the MEMOIR paper formulation."""

    # Quality score weights (Eq. 3)
    lambda_sla: float = 0.45
    lambda_res: float = 0.35
    lambda_stab: float = 0.20
    vmax: float = 1.0
    umax: float = 1.0
    delta_imax: float = 5.0
    min_quality_retain: float = 0.35

    # Reward weights (Eq. 11)
    alpha_sla: float = 1.0
    beta_res: float = 0.6
    gamma_stab: float = 0.25

    # Memory / retrieval
    memory_dim: int = 32
    top_k: int = 5
    memory_capacity: int = 4096
    # quality_aware: FAISS/similarity shortlist then re-rank by z (Eq. 7 default)
    # similarity: Top-K by embedding similarity only (no quality re-rank)
    retrieval_ranking: str = "quality_aware"
    llm_interval_seconds: float = 60.0

    # Dreamer / short-horizon controller
    latent_dim: int = 64
    hidden_dim: int = 128
    imagination_horizon: int = 3
    lambda_act: float = 1.0  # weight on CE(π(h_t), ā_t) toward imagination-preferred action
    sequence_length: int = 8
    burn_in_steps: int = 3
    multi_step_weights: tuple[float, ...] = (1.0, 0.5, 0.25)
    world_model_warmup: int = 1_000
    target_ema_tau: float = 0.995
    train_every: int = 4
    batch_size: int = 32
    replay_capacity: int = 10_000
    learning_rate: float = 3e-4
    actor_learning_rate: float = 1e-4
    gamma: float = 0.99
    device: str = "cpu"
    # Lipschitz world model + conservative imagination decisions
    lipschitz_world_model: bool = True
    imagination_decision_margin: float = 0.05

    # Scaling defaults (overridden by LLM guidance)
    default_imin: int = 1
    default_imax: int = 5

    # LLM
    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:1.7b"
    llm_timeout_seconds: float = 90.0
    # Optional MoP hypotheses are separate from the unchanged guidance vector.
    mop_enabled: bool = False
    mop_llm_hypotheses: bool = False

    # Persistence
    data_dir: Path = field(default_factory=lambda: Path("storage/logs/agents/memoir"))

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
