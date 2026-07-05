"""API request and response schemas."""

from __future__ import annotations

from pydantic import BaseModel


class EncodeRequest(BaseModel):
    return_attention: bool = False
    experiment_id: str = "default"
    use_live_telemetry: bool = True


class EncodeResponse(BaseModel):
    latent_embedding: list[float]
    embedding_dim: int
    num_nodes: int
    inference_latency_ms: float
    timestamp: float
    node_embeddings: list[list[float]] | None = None
    attention_weights: list[list[list[float]]] | None = None


class HealthResponse(BaseModel):
    status: str
    prometheus: bool
    encoder_ready: bool
    embedding_dim: int
    uptime_seconds: float
