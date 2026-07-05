"""Graph Transformer encoder for system state compression."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_builder.graph_snapshot import GraphSnapshot
from telemetry.schemas.config import EncoderConfig, load_encoder_config


@dataclass
class EncoderOutput:
    """Output from the Graph Transformer encoder."""

    latent_embedding: list[float]
    node_embeddings: list[list[float]] = field(default_factory=list)
    attention_weights: list[list[list[float]]] | None = None
    inference_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "latent_embedding": self.latent_embedding,
            "embedding_dim": len(self.latent_embedding),
            "num_nodes": len(self.node_embeddings),
            "inference_latency_ms": self.inference_latency_ms,
            "metadata": self.metadata,
        }
        if self.node_embeddings:
            result["node_embeddings"] = self.node_embeddings
        if self.attention_weights is not None:
            result["attention_weights"] = self.attention_weights
        return result


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for graph nodes."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        return x + self.pe[:, : x.size(1)]


class GraphAttentionLayer(nn.Module):
    """Multi-head self-attention with edge feature bias."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        edge_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = self.d_k**-0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Linear(edge_dim, num_heads)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with optional edge-aware attention bias."""
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if edge_index.size(1) > 0:
            edge_bias = self._compute_edge_bias(edge_index, edge_features, seq_len, batch_size)
            scores = scores + edge_bias

        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        out = self.out_proj(out)

        return out, attn_weights

    def _compute_edge_bias(
        self,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        seq_len: int,
        batch_size: int,
    ) -> torch.Tensor:
        """Compute edge-aware attention bias matrix."""
        bias = torch.zeros(batch_size, self.num_heads, seq_len, seq_len, device=edge_index.device)
        if edge_index.size(1) == 0:
            return bias

        src, dst = edge_index[0], edge_index[1]
        edge_bias_vals = self.edge_bias(edge_features).transpose(0, 1)
        for h in range(self.num_heads):
            bias[:, h, src, dst] = edge_bias_vals[h]
            bias[:, h, dst, src] = edge_bias_vals[h]
        return bias


class TransformerEncoderBlock(nn.Module):
    """Single Graph Transformer encoder block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        edge_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention = GraphAttentionLayer(d_model, num_heads, edge_dim, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with pre-norm residual connections."""
        attn_out, attn_weights = self.attention(self.norm1(x), edge_index, edge_features, mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class GraphTransformerEncoder(nn.Module):
    """
    Graph Transformer encoder for cloud-edge system state.

    Compresses variable-size graphs into fixed-size latent embeddings
    suitable for external RL agents (PPO/SAC/DQN).
    """

    def __init__(self, config: EncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or load_encoder_config()
        d_model = self.config.embedding_dim

        self.node_embed = nn.Linear(self.config.node_input_dim, d_model)
        self.edge_embed = nn.Linear(self.config.edge_input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, self.config.max_seq_len)
        self.type_embedding = nn.Embedding(3, d_model)

        self.layers = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model,
                    self.config.num_heads,
                    self.config.ffn_dim,
                    d_model,
                    self.config.dropout,
                )
                for _ in range(self.config.num_layers)
            ]
        )

        self.global_pool = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        node_types: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, Any]:
        """Encode graph into latent representation."""
        x = self.node_embed(node_features)
        x = x + self.type_embedding(node_types)
        x = self.pos_encoding(x)

        all_attention: list[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, edge_index, edge_features, mask)
            if return_attention:
                all_attention.append(attn.detach())

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            pooled = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            pooled = x.mean(dim=1)

        latent = self.output_proj(self.global_pool(pooled))

        result: dict[str, Any] = {
            "latent_embedding": latent,
            "node_embeddings": x,
        }
        if return_attention:
            result["attention_weights"] = all_attention
        return result

    def encode_snapshot(
        self,
        snapshot: GraphSnapshot,
        device: str = "cpu",
        return_attention: bool = False,
    ) -> EncoderOutput:
        """Encode a GraphSnapshot into latent embedding."""
        import time

        start = time.time()
        self.eval()

        node_features = torch.tensor(
            [n.features for n in snapshot.nodes], dtype=torch.float32, device=device
        ).unsqueeze(0)

        type_map = {"cloud": 0, "edge": 1, "service": 2}
        node_types = torch.tensor(
            [type_map.get(n.node_type.value, 0) for n in snapshot.nodes],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

        node_index = snapshot.node_index()
        edge_src, edge_dst, edge_feats = [], [], []
        for edge in snapshot.edges:
            if edge.source in node_index and edge.target in node_index:
                edge_src.append(node_index[edge.source])
                edge_dst.append(node_index[edge.target])
                edge_feats.append(edge.features)

        if edge_src:
            edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=device)
            edge_features = torch.tensor(edge_feats, dtype=torch.float32, device=device)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
            edge_features = torch.zeros(0, self.config.edge_input_dim, device=device)

        edge_features_proj = self.edge_embed(
            F.pad(
                edge_features,
                (0, max(0, self.config.edge_input_dim - edge_features.size(-1))),
            )[:, : self.config.edge_input_dim]
            if edge_features.size(0) > 0
            else torch.zeros(0, self.config.edge_input_dim, device=device)
        )

        num_nodes = len(snapshot.nodes)
        mask = torch.ones(1, num_nodes, dtype=torch.bool, device=device)

        with torch.no_grad():
            output = self.forward(
                node_features,
                edge_index,
                edge_features_proj,
                node_types,
                mask,
                return_attention=return_attention,
            )

        elapsed = (time.time() - start) * 1000
        latent = output["latent_embedding"].squeeze(0).cpu().tolist()
        node_embs = output["node_embeddings"].squeeze(0).cpu().tolist()

        attn_weights = None
        if return_attention and "attention_weights" in output:
            attn_weights = [
                layer_attn.squeeze(0).cpu().tolist() for layer_attn in output["attention_weights"]
            ]

        return EncoderOutput(
            latent_embedding=latent,
            node_embeddings=node_embs,
            attention_weights=attn_weights,
            inference_latency_ms=elapsed,
            metadata={"num_nodes": num_nodes, "num_edges": len(snapshot.edges)},
        )
