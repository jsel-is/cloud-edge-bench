"""Tests for HTTP traffic generation."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from traffic.generator import RealTrafficGenerator
from traffic.service_catalog import build_targets, resolve_host


def test_build_targets_from_experiment_services() -> None:
    targets = build_targets(["online-boutique", "teastore"])
    keys = {t.key for t in targets}
    assert "online_boutique" in keys
    assert "teastore" in keys


def test_resolve_host_local_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CEB_TRAFFIC_BOUTIQUE_URL", raising=False)
    monkeypatch.setenv("CEB_TRAFFIC_MODE", "local")
    assert resolve_host("online_boutique", "http://in-cluster") == "http://localhost:8880"


@pytest.mark.asyncio
async def test_traffic_generator_sends_requests() -> None:
    generator = RealTrafficGenerator()
    mock_response = MagicMock(status_code=200)

    with patch.object(generator, "_probe_targets", new_callable=AsyncMock) as probe:
        probe.return_value = build_targets(["online-boutique"])[:1]
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = mock_response
            summary = await generator.run_profile(
                "constant",
                {"users": 2},
                duration=3,
                services=["online-boutique"],
            )

    assert summary["traffic_enabled"] is True
    assert summary["requests_total"] > 0
    assert summary["requests_ok"] > 0
    samples = generator.consume_latency_samples()
    assert len(samples) > 0
    assert all(x >= 0 for x in samples)
