"""Tests for LLM cluster advisor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from api.gui.advisor import (
    _extract_json,
    _fallback_response,
    analyze_cluster,
    build_advisor_context,
    start_ollama_serve,
    stop_ollama_serve,
)
from api.gui.app import create_gui_app
from storage.advisor_store import AdvisorStore


def test_extract_json_from_fence() -> None:
    raw = '```json\n{"summary": "ok", "severity": "healthy", "remediations": []}\n```'
    parsed = _extract_json(raw)
    assert parsed["summary"] == "ok"


def test_build_advisor_context() -> None:
    dashboard = {
        "experiment": {"id": "disaster", "status": "running"},
        "latency": {"p95_ms": 250, "current_ms": 200},
        "success_rate": {"pct": 98, "sla_status": "warning"},
        "node_load": [{"name": "edge-1", "utilization": 90, "cpu_pct": 80, "memory_pct": 90}],
        "cluster_table": [
            {
                "service": "frontend",
                "latency_ms": 250,
                "cpu_pct": 70,
                "memory_pct": 60,
                "replicas": "2/2",
                "status": "Running",
            }
        ],
    }
    controllers = {
        "selected_id": "dueling_ddqn",
        "mode": "active",
        "monitor": {"last_action": "scale_up", "target_service": "frontend"},
        "timeline": [],
    }
    ctx = build_advisor_context(dashboard, controllers)
    assert ctx["experiment"]["status"] == "running"
    assert ctx["services"][0]["service"] == "frontend"
    assert ctx["controller"]["mode"] == "active"


def test_fallback_response_high_latency() -> None:
    context = {
        "sla": {"latency_ms": {"p95_ms": 350}, "success_rate": {"pct": 99, "sla_status": "healthy"}},
        "services": [{"service": "frontend"}],
        "nodes": [],
        "experiment": {"status": "idle"},
    }
    result = _fallback_response(context, "offline")
    assert result["fallback"] is True
    assert result["severity"] == "critical"
    assert any(r["action_type"] == "scale_up" for r in result["remediations"])


@pytest.mark.asyncio
async def test_analyze_cluster_uses_fallback_on_http_error() -> None:
    context = {
        "sla": {"latency_ms": {"p95_ms": 100}, "success_rate": {"pct": 100, "sla_status": "healthy"}},
        "services": [],
        "nodes": [],
        "experiment": {"status": "idle"},
    }
    import httpx

    with patch("api.gui.advisor._chat_ollama", new_callable=AsyncMock) as mock_chat:
        mock_chat.side_effect = httpx.ConnectError("refused")
        result = await analyze_cluster(context)
    assert result["fallback"] is True


def test_advisor_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = AdvisorStore(base_dir=tmp_path)
    monkeypatch.setattr("api.gui.advisor.AdvisorStore", lambda: store)
    monkeypatch.setattr("storage.advisor_store.AdvisorStore", lambda base_dir=None: store)

    client = TestClient(create_gui_app())

    config = client.get("/api/advisor/config")
    assert config.status_code == 200
    assert "provider" in config.json()

    mock_payload = {
        "experiment": {"id": "normal", "status": "idle"},
        "latency": {"p95_ms": 100},
        "success_rate": {"pct": 100, "sla_status": "healthy"},
        "node_load": [],
        "cluster_table": [],
        "controllers": {"mode": "stopped", "monitor": {}, "timeline": []},
    }

    async def mock_snapshot(self, jobs=None):
        return {
            **mock_payload,
            "experiments": [],
            "active_job": None,
            "recent_jobs": [],
        }

    monkeypatch.setattr("api.gui.dashboard.DashboardService.build_snapshot", mock_snapshot)

    class MockManager:
        def snapshot(self):
            return mock_payload["controllers"]

    monkeypatch.setattr("api.gui.controller_routes.get_controller_manager", lambda: MockManager())

    with patch(
        "api.gui.advisor.analyze_cluster",
        new_callable=AsyncMock,
        return_value={
            "summary": "All good",
            "severity": "healthy",
            "remediations": [],
            "provider": "ollama",
            "model": "llama3.2",
            "fallback": False,
        },
    ):
        response = client.post("/api/advisor/analyze", json={"message": "check cluster"})
    assert response.status_code == 200
    body = response.json()
    assert body["analysis"]["summary"] == "All good"
    assert "context" in body
    assert len(body["messages"]) == 2


def test_advisor_chat_and_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = AdvisorStore(base_dir=tmp_path)
    monkeypatch.setattr("api.gui.advisor.AdvisorStore", lambda: store)
    monkeypatch.setattr("storage.advisor_store.AdvisorStore", lambda base_dir=None: store)

    client = TestClient(create_gui_app())

    put = client.put("/api/advisor/model", json={"model": "qwen3:4b"})
    assert put.status_code == 200
    assert put.json()["model"] == "qwen3:4b"

    config = client.get("/api/advisor/config")
    assert config.json()["model"] == "qwen3:4b"

    chat = client.get("/api/advisor/chat")
    assert chat.status_code == 200
    assert chat.json()["messages"] == []

    store.append_messages([{"role": "user", "content": "hello", "timestamp": 1.0}])
    chat = client.get("/api/advisor/chat")
    assert len(chat.json()["messages"]) == 1

    cleared = client.delete("/api/advisor/chat")
    assert cleared.status_code == 200
    assert client.get("/api/advisor/chat").json()["messages"] == []


def test_start_ollama_when_already_running(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "api.gui.advisor._check_llm_health_sync",
        lambda: {"reachable": True, "provider": "ollama", "base_url": "http://localhost:11434", "models": []},
    )
    result = start_ollama_serve()
    assert result["already_running"] is True
    assert result["reachable"] is True


def test_stop_ollama_when_not_managed() -> None:
    result = stop_ollama_serve()
    assert result["stopped"] is False
    assert result["was_managed"] is False
