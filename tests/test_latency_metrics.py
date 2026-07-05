"""Tests for latency computation."""

from storage.metrics import compute_latency, _collect_latency_samples_ms


def test_compute_latency_from_prometheus_seconds() -> None:
    result = compute_latency(
        {"frontend:latency_p50": 0.045, "checkoutservice:latency_p50": 0.080},
        {},
    )
    assert result["available"] is True
    assert result["current_ms"] == 45.0
    assert result["mean_ms"] > 40


def test_compute_latency_from_probe_ms() -> None:
    result = compute_latency({"frontend:probe_latency_ms": 87.5}, {})
    assert result["available"] is True
    assert result["current_ms"] == 87.5


def test_compute_latency_from_network_matrix() -> None:
    result = compute_latency({}, {"cloud-1->edge-1:latency_ms": 22.0, "cloud-1->edge-2:latency_ms": 31.0})
    assert result["available"] is True
    assert result["p95_ms"] >= 22.0


def test_compute_latency_unavailable_without_fallback() -> None:
    result = compute_latency({}, {})
    assert result["available"] is False
    assert result["current_ms"] == 0.0
    assert result["source"] == "unavailable"


def test_collect_latency_samples_ignores_zero() -> None:
    assert _collect_latency_samples_ms({"frontend:latency_p50": 0.0}, {}) == []
