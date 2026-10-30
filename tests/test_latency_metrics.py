"""Tests for latency computation."""

from storage.metrics import compute_latency, percentile_ms, _collect_latency_samples_ms


def test_percentile_ms_p95_not_equal_mean() -> None:
    samples = [10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0, 50.0, 200.0]
    p95 = percentile_ms(samples, 0.95)
    mean = sum(samples) / len(samples)
    assert p95 > mean
    assert p95 >= 50.0


def test_compute_latency_from_request_samples_uses_true_p95() -> None:
    samples = [10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0, 50.0, 200.0]
    result = compute_latency({}, {}, request_latencies_ms=samples)
    assert result["available"] is True
    assert result["source"] == "traffic_generator"
    assert result["mean_ms"] == round(sum(samples) / len(samples), 1)
    assert result["p95_ms"] == round(percentile_ms(samples, 0.95), 1)
    assert result["p95_ms"] != result["mean_ms"]
    assert result["current_ms"] == 200.0


def test_compute_latency_from_prometheus_uses_p95_series() -> None:
    result = compute_latency(
        {
            "frontend:latency_p50": 0.045,
            "frontend:latency_p95": 0.180,
            "checkoutservice:latency_p95": 0.220,
        },
        {},
    )
    assert result["available"] is True
    assert result["source"] == "prometheus"
    assert result["mean_ms"] == 45.0
    assert result["p95_ms"] == 220.0  # max of p95 series
    assert result["p95_ms"] != result["mean_ms"]


def test_compute_latency_from_probe_ms() -> None:
    result = compute_latency({"frontend:probe_latency_ms": 87.5}, {})
    assert result["available"] is True
    assert result["current_ms"] == 87.5
    assert result["p95_ms"] == 87.5


def test_compute_latency_from_network_matrix() -> None:
    result = compute_latency(
        {},
        {
            "cloud-1->edge-1:latency_ms": 22.0,
            "cloud-1->edge-2:latency_ms": 31.0,
            "cloud-1->edge-3:latency_ms": 80.0,
        },
    )
    assert result["available"] is True
    assert result["p95_ms"] >= 31.0
    assert result["mean_ms"] != result["p95_ms"]


def test_compute_latency_unavailable_without_fallback() -> None:
    result = compute_latency({}, {})
    assert result["available"] is False
    assert result["current_ms"] == 0.0
    assert result["source"] == "unavailable"


def test_collect_latency_samples_ignores_zero() -> None:
    assert _collect_latency_samples_ms({"frontend:latency_p50": 0.0}, {}) == []
