"""Graph Transformer encoding for controller observations."""

from __future__ import annotations

import time
from typing import Any

from common.logging import get_logger
from encoder.inference import StateEncoderService
from graph_builder.topology import GraphBuilder, SystemGraph
from telemetry.schemas.config import load_encoder_config

logger = get_logger(__name__)


class ObservationEncoder:
    """Build graph snapshots and latent embeddings from live telemetry."""

    def __init__(
        self,
        graph_builder: GraphBuilder | None = None,
        encoder: StateEncoderService | None = None,
    ) -> None:
        self._graph_builder = graph_builder or GraphBuilder()
        self._encoder = encoder or StateEncoderService()
        self._embedding_dim = load_encoder_config().embedding_dim

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def build_graph(self, telemetry: dict[str, Any]) -> SystemGraph:
        return self._graph_builder.build_from_telemetry(telemetry)

    def encode_embedding(self, telemetry: dict[str, Any]) -> tuple[list[float], dict[str, Any]]:
        """Return Graph Transformer latent vector and metadata."""
        graph = self.build_graph(telemetry)
        output = self._encoder.encode(graph.snapshot)
        meta = {
            "graph_id": f"graph_{int(time.time())}",
            "embedding_dim": len(output.latent_embedding),
            "num_nodes": output.metadata.get("num_nodes", 0),
            "num_edges": output.metadata.get("num_edges", 0),
            "encoder_latency_ms": round(output.inference_latency_ms, 2),
            "encoder": "graph_transformer",
        }
        vector = [round(float(v), 6) for v in output.latent_embedding]
        return vector, meta

    def graph_summary(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        graph = self.build_graph(telemetry)
        snapshot = graph.snapshot
        return {
            "graph_id": f"graph_{int(time.time())}",
            "num_nodes": len(snapshot.nodes),
            "num_edges": len(snapshot.edges),
            "node_ids": [node.id for node in snapshot.nodes[:32]],
        }
