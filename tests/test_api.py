"""Tests for FastAPI endpoints."""

from fastapi.testclient import TestClient

from api.main import create_app


def test_health_endpoint() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "embedding_dim" in data
    assert data["embedding_dim"] == 256


def test_vpa_endpoint() -> None:
    app = create_app()
    client = TestClient(app)
    response = client.get("/vpa")
    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
