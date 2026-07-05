"""Tests for Graph Transformer observations in the controller loop."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from controllers.encoding import ObservationEncoder
from controllers.manager import ControllerManager
from encoder.model import EncoderOutput
from graph_builder.graph_snapshot import GraphSnapshot
from graph_builder.topology import SystemGraph
from storage.controller_io import ControllerStorage


@pytest.fixture
def manager(tmp_path) -> ControllerManager:
    storage = ControllerStorage(base_dir=tmp_path)
    mock_encoder = MagicMock(spec=ObservationEncoder)
    mock_encoder.embedding_dim = 256
    mock_encoder.encode_embedding.return_value = (
        [0.1] * 256,
        {
            "graph_id": "graph_test",
            "embedding_dim": 256,
            "num_nodes": 4,
            "num_edges": 3,
            "encoder_latency_ms": 2.5,
            "encoder": "graph_transformer",
        },
    )
    return ControllerManager(
        storage=storage,
        executor=MagicMock(),
        observation_encoder=mock_encoder,
    )


@pytest.mark.asyncio
async def test_build_observation_uses_graph_transformer(manager) -> None:
    config = {"observation_type": "embedding", "target_services": ["frontend"], "min_replicas": 1, "max_replicas": 5}
    telemetry = {"application_metrics": {}, "network_metrics": {}}
    obs = await manager._build_observation(
        config,
        {"services": [{"service": "frontend", "running_pods": 2}]},
        {},
        {"success_pct": 99.0},
        {"p95_ms": 50.0},
        telemetry,
    )
    assert len(obs.observation["embedding"]) == 256
    assert obs.observation["metadata"]["encoder"] == "graph_transformer"
    manager._observation_encoder.encode_embedding.assert_called_once_with(telemetry)


@pytest.mark.asyncio
async def test_build_observation_fallback_on_encoder_error(tmp_path) -> None:
    storage = ControllerStorage(base_dir=tmp_path)
    mock_encoder = MagicMock(spec=ObservationEncoder)
    mock_encoder.embedding_dim = 256
    mock_encoder.encode_embedding.side_effect = RuntimeError("encode failed")
    manager = ControllerManager(storage=storage, executor=MagicMock(), observation_encoder=mock_encoder)

    obs = await manager._build_observation(
        {"observation_type": "embedding", "target_services": ["frontend"]},
        {"services": [{"service": "frontend", "running_pods": 1, "avg_cpu_utilization_pct": 10, "avg_memory_utilization_pct": 20}]},
        {},
        {"success_pct": 100.0},
        {"p95_ms": 12.0},
        {},
    )
    assert len(obs.observation["embedding"]) == 256
    assert obs.observation["metadata"]["encoder"] == "fallback_simple"


def test_observation_encoder_with_mocked_graph() -> None:
    mock_builder = MagicMock()
    mock_graph = MagicMock(spec=SystemGraph)
    mock_graph.snapshot = GraphSnapshot(timestamp=time.time(), nodes=[], edges=[])
    mock_builder.build_from_telemetry.return_value = mock_graph

    mock_state_encoder = MagicMock()
    mock_state_encoder.encode.return_value = EncoderOutput(
        latent_embedding=[0.5] * 256,
        inference_latency_ms=1.2,
        metadata={"num_nodes": 2, "num_edges": 1},
    )

    encoder = ObservationEncoder(graph_builder=mock_builder, encoder=mock_state_encoder)
    vector, meta = encoder.encode_embedding({"application_metrics": {}})

    assert len(vector) == 256
    assert meta["encoder"] == "graph_transformer"
    assert meta["embedding_dim"] == 256
