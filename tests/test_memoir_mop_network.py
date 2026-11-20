"""Forward measured node-pair probe samples without manufacturing P95 or effects."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from papers.memoir.intervention.logger import InterventionLogger
from papers.memoir.intervention.mixture.orchestrator import MixtureOrchestrator
from papers.memoir.intervention.schema import DreamerDecision, MoPConfig
from papers.memoir.intervention.telemetry import build_state, manager_metadata
from telemetry.collectors.collector import TelemetryCollector


def sample(**changes):
    return {
        "source_node": "cloud-1",
        "destination_node": "edge-1",
        "probe_duration_ms": 12.5,
        "measured_at": 1000.0,
        "source": "network-prober",
        "statistic": "single_probe_duration",
        **changes,
    }


def parsed_state(payload):
    return build_state(
        {"metadata": {"mop": payload}},
        {},
        timestamp=1001.0,
        experiment_id="matrix-test",
        dreamer=DreamerDecision("frontend", 1, 2),
    )


@pytest.mark.asyncio
async def test_acquisition_preserves_legacy_matrix_and_measured_provenance():
    prometheus = MagicMock(
        query=AsyncMock(
            return_value=[
                {
                    "metric": {"source": "cloud-1", "destination": "edge-1"},
                    "value": [1000, "12.5"],
                },
                {
                    "metric": {"source": "edge-1", "destination": "cloud-1"},
                    "value": [1000, "0"],
                },
                {"metric": {"source": "missing", "destination": "edge-1"}},
            ]
        )
    )
    collector = TelemetryCollector(prometheus=prometheus, vpa=MagicMock())
    matrix = await collector._collect_latency_matrix()
    prometheus.query.assert_awaited_once_with(
        'probe_duration_seconds{job="network-prober"} * 1000'
    )
    assert matrix["cloud-1->edge-1:latency_ms"] == 12.5
    assert matrix["cloud-1->edge-1:rtt_ms"] == 25  # existing consumers unchanged
    assert collector._network_probe_measurements == [
        sample(),
        sample(
            source_node="edge-1",
            destination_node="cloud-1",
            probe_duration_ms=0,
        ),
    ]
    assert all(
        s["source_node"] != "missing" for s in collector._network_probe_measurements
    )


@pytest.mark.asyncio
async def test_collect_all_publishes_samples_without_second_acquisition(monkeypatch):
    prometheus = MagicMock(
        health_check=AsyncMock(return_value=True),
        query=AsyncMock(
            return_value=[
                {
                    "metric": {"source": "cloud-1", "destination": "edge-1"},
                    "value": [1000, "12.5"],
                }
            ]
        ),
    )
    collector = TelemetryCollector(prometheus=prometheus, vpa=MagicMock())
    monkeypatch.setattr(
        collector,
        "_collect_category",
        AsyncMock(return_value={"frontend:latency_p95": 0.1}),
    )
    monkeypatch.setattr(collector, "_collect_vpa_metrics", AsyncMock(return_value={}))
    telemetry = await collector.collect_all()
    prometheus.query.assert_awaited_once()
    assert telemetry["network_probe_measurements"] == [sample()]
    assert telemetry["network_metrics"]["cloud-1->edge-1:rtt_ms"] == 25
    prometheus.query.side_effect = RuntimeError("offline")
    telemetry = await collector.collect_all()
    assert telemetry["network_probe_measurements"] == []  # no stale cached samples


def test_forwarding_and_logging_keep_probe_duration_separate_from_sla(tmp_path):
    telemetry = {"network_probe_measurements": [sample()]}
    payload = manager_metadata(
        [{"name": "frontend", "running_pods": 2}],
        telemetry,
        {},
        workload_source="kubernetes",
        metrics_source="none",
        sla_threshold_ms=200,
    )
    state = parsed_state(payload)
    assert state.network_latency_samples[0].probe_duration_ms == 12.5
    assert state.network_latency_samples[0].measured_at == 1000
    assert state.p95_latency_ms is None
    assert "network_latency_samples" not in state.missing_telemetry
    assert "p95_latency_ms" in state.missing_telemetry
    record = MixtureOrchestrator(MoPConfig(router="all")).evaluate(state)
    logger = InterventionLogger(tmp_path / "decisions.jsonl")
    logger.write(record)
    logged = json.loads(logger.path.read_text())
    assert (
        logged["state"]["network_latency_samples"][0]["statistic"]
        == "single_probe_duration"
    )
    assert logged["arbitration"]["status"] == "no_recommendation"
    assert logged["predictor_version"] == "unavailable-v1"


def test_graph_defaults_and_derived_rtt_are_not_acquired_samples():
    payload = manager_metadata(
        [],
        {
            "network_metrics": {
                "cloud-1->edge-1:latency_ms": 10,
                "cloud-1->edge-1:rtt_ms": 20,
            }
        },
        {"edges": [{"features": [999], "edge_type": "network"}]},
    )
    assert parsed_state(payload).network_latency_samples == ()
    assert "network_latency_samples" in parsed_state(payload).missing_telemetry


@pytest.mark.parametrize(
    "changes",
    [
        {"probe_duration_ms": float("nan")},
        {"probe_duration_ms": -1},
        {"measured_at": 1002},
        {"source": "graph_default"},
        {"statistic": "p95"},
        {"source_node": ""},
    ],
)
def test_invalid_or_mislabelled_samples_remain_missing(changes):
    assert not parsed_state(
        {"network_latency_samples": [sample(**changes)]}
    ).network_latency_samples
