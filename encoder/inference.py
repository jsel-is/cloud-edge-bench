"""High-level inference service wrapping the Graph Transformer."""

from __future__ import annotations

from pathlib import Path

import torch

from telemetry.schemas.config import EncoderConfig, get_settings, load_encoder_config
from encoder.model import GraphTransformerEncoder
from encoder.model import EncoderOutput
from graph_builder.graph_snapshot import GraphSnapshot
from common.logging import get_logger

logger = get_logger(__name__)


class StateEncoderService:
    """Service for encoding system state graphs into latent vectors."""

    def __init__(
        self,
        config: EncoderConfig | None = None,
        checkpoint_path: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or load_encoder_config()
        settings = get_settings()
        self.device = device or settings.device
        self.model = GraphTransformerEncoder(self.config).to(self.device)
        self.model.eval()

        ckpt = checkpoint_path or settings.model_checkpoint
        if ckpt and Path(ckpt).exists():
            self.load_checkpoint(Path(ckpt))
        else:
            self._initialize_weights()
            logger.info("encoder_initialized_random_weights")

    def _initialize_weights(self) -> None:
        """Xavier initialization for reproducibility."""
        for param in self.model.parameters():
            if param.dim() > 1:
                torch.nn.init.xavier_uniform_(param)

    def load_checkpoint(self, path: Path) -> None:
        """Load model weights from checkpoint."""
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        logger.info("encoder_checkpoint_loaded", path=str(path))

    def save_checkpoint(self, path: Path) -> None:
        """Save model weights to checkpoint."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info("encoder_checkpoint_saved", path=str(path))

    def encode(
        self,
        snapshot: GraphSnapshot,
        return_attention: bool = False,
    ) -> EncoderOutput:
        """Encode graph snapshot into latent embedding."""
        return self.model.encode_snapshot(
            snapshot,
            device=self.device,
            return_attention=return_attention,
        )

    @property
    def embedding_dim(self) -> int:
        """Return output embedding dimension."""
        return self.config.embedding_dim
