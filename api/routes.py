"""FastAPI route handlers."""

from __future__ import annotations

import time
from typing import Any

from fastapi import HTTPException

from api.schemas import EncodeRequest, EncodeResponse, HealthResponse
from common.logging import get_logger
from encoder.inference import StateEncoderService
from graph_builder.topology import GraphBuilder, SystemGraph
from storage.manager import StorageManager
from telemetry.collectors.collector import TelemetryCollector
from telemetry.collectors.vpa import VPARecommender

logger = get_logger(__name__)

_encoder: StateEncoderService | None = None
_graph_builder: GraphBuilder | None = None
_collector: TelemetryCollector | None = None
_storage: StorageManager | None = None
_start_time = time.time()


def get_encoder() -> StateEncoderService:
    global _encoder
    if _encoder is None:
        _encoder = StateEncoderService()
    return _encoder


def get_graph_builder() -> GraphBuilder:
    global _graph_builder
    if _graph_builder is None:
        _graph_builder = GraphBuilder()
    return _graph_builder


def get_collector() -> TelemetryCollector:
    global _collector
    if _collector is None:
        _collector = TelemetryCollector()
    return _collector


def get_storage() -> StorageManager:
    global _storage
    if _storage is None:
        _storage = StorageManager()
    return _storage


async def encode_state(request: EncodeRequest) -> EncodeResponse:
    encoder = get_encoder()
    builder = get_graph_builder()
    storage = get_storage()

    if request.use_live_telemetry:
        collector = get_collector()
        telemetry = await collector.collect_all()
        storage.save_telemetry(telemetry, request.experiment_id)
        graph = builder.build_from_telemetry(telemetry)
    else:
        last = builder.get_last_snapshot()
        if last is None:
            raise HTTPException(status_code=404, detail="No graph snapshot available")
        graph = SystemGraph(last)

    storage.save_graph(graph.snapshot, request.experiment_id)
    output = encoder.encode(graph.snapshot, return_attention=request.return_attention)
    storage.save_embedding(output, request.experiment_id)

    return EncodeResponse(
        latent_embedding=output.latent_embedding,
        embedding_dim=len(output.latent_embedding),
        num_nodes=output.metadata.get("num_nodes", 0),
        inference_latency_ms=output.inference_latency_ms,
        timestamp=time.time(),
        node_embeddings=output.node_embeddings if request.return_attention else None,
        attention_weights=output.attention_weights if request.return_attention else None,
    )


async def get_state() -> dict[str, Any]:
    builder = get_graph_builder()
    collector = get_collector()
    telemetry = await collector.collect_all()
    graph = builder.build_from_telemetry(telemetry)
    return graph.to_dict()


async def health_check() -> HealthResponse:
    collector = get_collector()
    sources = await collector.health_check()
    encoder = get_encoder()
    return HealthResponse(
        status="healthy" if sources.get("prometheus", False) else "degraded",
        prometheus=sources.get("prometheus", False),
        encoder_ready=True,
        embedding_dim=encoder.embedding_dim,
        uptime_seconds=time.time() - _start_time,
    )


async def get_vpa_recommendations() -> dict[str, Any]:
    vpa = VPARecommender()
    recommendations = await vpa.get_recommendations()
    return {
        "recommendations": recommendations,
        "report": vpa.format_recommendations(recommendations),
    }
