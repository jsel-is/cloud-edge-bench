from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from experiments.mind_controller_scalability import (
    build_service_inputs,
    run_mind_interval,
)
from scripts.analyze_mind_hpa_density import aggregate_condition, write_outputs


class _FrozenAgent:
    def __init__(self) -> None:
        self.epsilon = 0.8
        self.steps = 17
        self.memory: list[Any] = []
        self.last_loss = None
        self.calls: list[str] = []

    def act(self, state: np.ndarray) -> int:
        self.calls.append("act")
        return 1

    def remember(self, *args: object, **kwargs: object) -> None:
        self.calls.append("remember")

    def replay(self) -> None:
        self.calls.append("replay")

    def train_step(self) -> None:
        self.calls.append("train_step")

    def save(self, path: str) -> None:
        self.calls.append("save")


def test_frozen_mind_act_is_immutable(monkeypatch) -> None:
    from external_agents.dqn import server

    agent = _FrozenAgent()
    monkeypatch.setattr(server, "_agent", agent)
    monkeypatch.setattr(server, "_EVAL_MODE", True)
    monkeypatch.setattr(server, "_load_checkpoint", lambda: None)
    monkeypatch.setattr(server, "_prev_state", np.zeros(server.OBSERVATION_DIM))
    monkeypatch.setattr(server, "_prev_action", 0)
    app = server.create_app()

    response = TestClient(app).post(
        "/act",
        json={
            "observation": {"embedding": [0.0] * server.OBSERVATION_DIM},
            "action_space": {"target_services": ["frontend"]},
        },
    )

    assert response.status_code == 200
    assert response.json()["metadata"]["eval_mode"] is True
    assert agent.epsilon == 0.0
    assert agent.steps == 17
    assert agent.calls == ["act"]
    assert TestClient(app).post("/checkpoint/save").json()["saved"] is False
    assert TestClient(app).post("/checkpoint/reset").json()["reset"] is False


def test_mind_interval_accounts_for_every_service() -> None:
    class Agent:
        def __init__(self) -> None:
            self.calls = 0

        def act(self, state: np.ndarray) -> int:
            self.calls += 1
            return 1

    services, states, rows = build_service_inputs(10, observation_dim=8, seed=7)
    agent = Agent()
    accepted = run_mind_interval(agent, services, states, rows)  # type: ignore[arg-type]
    assert agent.calls == len(services) == 10
    assert accepted == 10


def test_live_suite_uses_fixed_isolated_service_sets() -> None:
    script = (
        Path(__file__).parents[1] / "scripts" / "run_mind_hpa_density_suite.sh"
    ).read_text(encoding="utf-8")

    def array(name: str) -> list[str]:
        match = re.search(rf"^{name}=\(([^)]*)\)", script, re.MULTILINE)
        assert match
        return match.group(1).split()

    five = array("SERVICES_5")
    ten = array("SERVICES_10")
    assert len(five) == 5
    assert len(ten) == 10
    assert set(five) < set(ten)
    assert "redis-cart" not in ten
    assert "teastore" not in " ".join(ten)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_density_aggregation_scopes_replicas_to_managed_services(tmp_path: Path) -> None:
    condition = tmp_path / "hpa_n5"
    experiment = condition / "experiment"
    condition.mkdir()
    (condition / "meta.json").write_text(
        json.dumps(
            {
                "condition": "hpa_n5",
                "controller": "hpa",
                "managed_service_count": 2,
                "managed_services": ["frontend", "cartservice"],
            }
        ),
        encoding="utf-8",
    )
    _write_csv(
        experiment / "latency.csv",
        ["timestamp", "p95_ms"],
        [{"timestamp": 1, "p95_ms": 100}, {"timestamp": 6, "p95_ms": 200}],
    )
    _write_csv(
        experiment / "success_rate.csv",
        ["timestamp", "success_pct"],
        [{"timestamp": 1, "success_pct": 98}, {"timestamp": 6, "success_pct": 100}],
    )
    _write_csv(
        experiment / "replica_utilization.csv",
        ["timestamp", "service", "running_replicas"],
        [
            {"timestamp": 1, "service": "frontend", "running_replicas": 2},
            {"timestamp": 1, "service": "cartservice", "running_replicas": 3},
            {"timestamp": 1, "service": "unmanaged", "running_replicas": 99},
            {"timestamp": 6, "service": "frontend", "running_replicas": 4},
            {"timestamp": 6, "service": "cartservice", "running_replicas": 2},
        ],
    )
    _write_csv(
        condition / "action_history.csv",
        ["latency_ms", "accepted", "old_replicas", "new_replicas"],
        [
            {
                "latency_ms": 1,
                "accepted": "True",
                "old_replicas": 1,
                "new_replicas": 2,
            },
            {
                "latency_ms": 3,
                "accepted": "True",
                "old_replicas": 2,
                "new_replicas": 2,
            },
        ],
    )

    result = aggregate_condition(condition)

    assert result["mean_end_to_end_p95_latency_ms"] == 150
    assert result["mean_success_rate_pct"] == 99
    assert result["mean_total_managed_replicas"] == 5.5
    assert result["mean_controller_decision_latency_ms"] == 2
    assert result["replica_change_count"] == 1
    assert result["observed_duration_seconds"] == 5

    write_outputs(tmp_path, [result])
    assert (tmp_path / "density_summary.csv").exists()
    assert (tmp_path / "density_summary.json").exists()
    assert (tmp_path / "comparison_table.md").exists()
    assert (tmp_path / "mind_hpa_density_ieee.pdf").exists()
    assert "managed-service-count sensitivity" in (
        tmp_path / "paper_ready_results.txt"
    ).read_text(encoding="utf-8").lower()
