"""Tests for cluster workload inspector."""

from telemetry.collectors.workload_view import ClusterWorkloadInspector, _parse_cpu, _parse_memory_bytes


def test_parse_cpu() -> None:
    assert _parse_cpu("100m") == 0.1
    assert _parse_cpu("2") == 2.0


def test_parse_memory() -> None:
    assert _parse_memory_bytes("128Mi") == 128 * 1024 * 1024


def test_demo_snapshot() -> None:
    inspector = ClusterWorkloadInspector()
    snapshot = inspector._demo_snapshot()
    assert snapshot["source"] == "demo"
    assert len(snapshot["pods"]) >= 1
    assert "service" in snapshot["pods"][0]
