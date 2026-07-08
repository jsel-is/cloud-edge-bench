"""Tests for dataset catalog and loading API."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.gui.app import create_gui_app
from api.gui.datasets import DatasetService


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    experiments = tmp_path / "logs" / "experiments" / "disaster"
    experiments.mkdir(parents=True)
    with (experiments / "latency.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "mean_ms", "p95_ms"])
        writer.writerow(["1.0", "120", "150"])
        writer.writerow(["2.0", "130", "160"])

    controllers = tmp_path / "logs" / "controllers"
    controllers.mkdir(parents=True)
    with (controllers / "action_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "action", "reward_preview"])
        writer.writerow(["3.0", "maintain", "0.1"])

    return tmp_path


def test_dataset_service_catalog_and_load(dataset_root: Path) -> None:
    service = DatasetService(base_dir=dataset_root)
    catalog = service.catalog()
    assert any(group["id"] == "experiments" for group in catalog["groups"])

    payload = service.load("experiments", "latency.csv", item="disaster")
    assert payload["row_count"] == 2
    assert payload["columns"] == ["timestamp", "mean_ms", "p95_ms"]
    assert payload["rows"][0]["mean_ms"] == "120"


def test_dataset_api_endpoints(dataset_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.gui.app.DatasetService", lambda: DatasetService(base_dir=dataset_root))
    client = TestClient(create_gui_app())

    catalog = client.get("/api/datasets/catalog")
    assert catalog.status_code == 200
    assert "groups" in catalog.json()

    loaded = client.get("/api/datasets/load", params={"group": "controllers", "file": "action_history.csv"})
    assert loaded.status_code == 200
    assert loaded.json()["rows"][0]["action"] == "maintain"

    missing = client.get(
        "/api/datasets/load",
        params={"group": "experiments", "file": "missing.csv", "item": "disaster"},
    )
    assert missing.status_code == 404
