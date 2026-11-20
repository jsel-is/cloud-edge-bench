"""Evidence, isolation and accounting contracts for MEMOIR-MoP shadow mode."""

from __future__ import annotations

import atexit
import importlib.util
import json
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import torch

from papers.memoir.intervention.candidates import candidate
from papers.memoir.intervention.costs import CostConfig, estimate
from papers.memoir.intervention.experiments import ExperimentMetrics, experiment_config
from papers.memoir.intervention.feasibility import check
from papers.memoir.intervention.logger import InterventionLogger, serializable
from papers.memoir.intervention.mixture.arbiter import CostAwareArbiter
from papers.memoir.intervention.mixture.dreamer_planner import DreamerPlanner
from papers.memoir.intervention.mixture.gate import (
    DeterministicGate,
    MemoryConditionedGate,
    PlannerUtilityEstimate,
)
from papers.memoir.intervention.mixture.graph_planner import GraphPlanner
from papers.memoir.intervention.mixture.memory import (
    InterventionExperience,
    InterventionMemory,
    MeasuredOutcome,
)
from papers.memoir.intervention.mixture.orchestrator import (
    MixtureOrchestrator,
    ShadowRunner,
)
from papers.memoir.intervention.mixture.recovery_planner import RecoveryPlanner
from papers.memoir.intervention.mixture.resource_planner import ResourcePlanner
from papers.memoir.intervention.predictor import Prediction, UnavailablePredictor
from papers.memoir.intervention.schema import (
    PLANNERS,
    DreamerDecision,
    Intervention,
    InterventionState,
    MoPConfig,
    NodeState,
    Proposal,
    RecentIntervention,
    ServiceState,
)
from papers.memoir.intervention.telemetry import (
    build_state,
    manager_metadata,
    validate_hypotheses,
)


@pytest.fixture
def config():
    return MoPConfig(enabled=True, max_cpu_millicores=4000, max_memory_mib=8192)


@pytest.fixture
def state():
    svc = ServiceState(
        "frontend",
        replicas=2,
        cpu_utilization_pct=90,
        memory_utilization_pct=80,
        cpu_request_millicores=500,
        cpu_limit_millicores=1000,
        memory_request_mib=512,
        memory_limit_mib=1024,
        cpu_usage_millicores=200,
        memory_usage_mib=200,
        cpu_throttled_ratio=0.2,
        memory_pressure=False,
        p95_latency_ms=80,
        request_rate_rps=100,
        workload_change_ratio=0.0,
        min_replicas=1,
        max_replicas=5,
        eligible_nodes=("edge",),
        placement_counts={"edge": 2},
    )
    node = NodeState("edge", 8000, 16384, 4000, 8192, 6000, 12000)
    return InterventionState(
        1000.0,
        "test-exp",
        "frontend",
        {"frontend": svc},
        {"edge": node},
        p95_latency_ms=150,
        sla_threshold_ms=200,
        dreamer=DreamerDecision("frontend", 2, 3, 0.5),
    )


def change_service(state, **kwargs):
    return replace(
        state,
        services={
            **state.services,
            state.target_service: replace(
                state.services[state.target_service], **kwargs
            ),
        },
    )


class MockPredictor:
    """Mock counterfactuals are restricted to tests."""

    version = "test-predictor-v1"
    trained = True

    def __init__(self, values=None, std=0):
        self.values = values or {}
        self.std = std

    def predict(self, state, action):
        return Prediction(
            True,
            self.values.get(action.kind, 100),
            self.std,
            predicted_at=state.timestamp,
            reason="test fixture",
        )


def proposal(kind, planner="resource", allocation="request", config=None):
    return Proposal(
        planner,
        candidate(kind, "frontend", config or MoPConfig(), allocation=allocation),
        "test proposal",
    )


def test_state_explicit_units_and_legacy_capacity_are_separate(state):
    observation = {
        "metadata": {
            "services": [{"name": "frontend", "running_pods": 2, "cpu_pct": 50}],
            "nodes": [{"name": "edge", "cpu_capacity": 100, "cpu_used": 80}],
            "sla": {"p95_latency_ms": 250},
            "mop": {
                "services": [asdict(state.services["frontend"])],
                "nodes": [asdict(state.nodes["edge"])],
                "sla_threshold_ms": 200,
            },
        }
    }
    parsed = build_state(
        observation, {}, timestamp=1000, experiment_id="x", dreamer=state.dreamer
    )
    assert parsed.services["frontend"].cpu_request_millicores == 500
    assert parsed.services["frontend"].memory_request_mib == 512
    assert parsed.nodes["edge"].allocatable_cpu_millicores == 8000
    assert parsed.p95_latency_ms == 250
    del observation["metadata"]["mop"]["nodes"]
    parsed = build_state(
        observation, {}, timestamp=1000, experiment_id="x", dreamer=state.dreamer
    )
    assert not parsed.nodes
    assert "physical_node_capacity_and_headroom" in parsed.missing_telemetry


def test_missing_invalid_and_zero_telemetry(state):
    observation = {
        "metadata": {
            "mop": {
                "services": [
                    {
                        "name": "frontend",
                        "replicas": 1.5,
                        "cpu_request_millicores": float("nan"),
                        "cpu_throttled_ratio": 2,
                        "memory_usage_mib": 0,
                        "cpu_utilization_pct": -1,
                    }
                ],
                "nodes": [
                    {
                        "name": "n",
                        "allocatable_cpu_millicores": 100,
                        "cpu_headroom_millicores": 200,
                    }
                ],
            }
        }
    }
    parsed = build_state(
        observation, {}, timestamp=1000, experiment_id="x", dreamer=state.dreamer
    )
    svc = parsed.services["frontend"]
    assert svc.replicas is None and svc.cpu_throttled_ratio is None
    assert svc.cpu_request_millicores is None and svc.cpu_utilization_pct is None
    assert svc.memory_usage_mib == 0 and svc.memory_request_mib is None
    assert parsed.nodes["n"].cpu_headroom_millicores is None
    assert "services.frontend.memory_request_mib" in parsed.missing_telemetry


def test_forwarding_converts_only_known_measured_units():
    rows = [{"name": "frontend", "running_pods": 2, "cpu_pct": 30}]
    payload = manager_metadata(
        rows,
        {
            "application_metrics": {
                "frontend:latency_p95": 0.23,
                "frontend:request_rate": 12,
            }
        },
        {},
        workload_source="kubernetes",
        metrics_source="none",
    )
    assert payload["services"][0]["p95_latency_ms"] == 230
    assert payload["services"][0]["request_rate_rps"] == 12
    assert payload["services"][0]["cpu_utilization_pct"] is None
    assert "cpu_request_millicores" not in payload["services"][0]
    demo = manager_metadata(rows, {}, {}, workload_source="demo")
    assert demo["services"][0]["replicas"] is None and demo["p95_latency_ms"] is None


@pytest.mark.parametrize(
    "kind,magnitude",
    [
        ("maintain", 0),
        ("replica_up", 1),
        ("replica_down", 1),
        ("cpu_up", 250),
        ("cpu_down", 250),
        ("memory_up", 128),
        ("memory_down", 128),
    ],
)
def test_candidate_magnitudes(kind, magnitude, config):
    action = candidate(kind, "frontend", config)
    assert action.magnitude == magnitude
    if kind.startswith(("cpu", "memory")):
        assert action.allocation == "request"


def test_configurable_steps_and_validation():
    cfg = MoPConfig(cpu_step_millicores=100, memory_step_mib=64, replica_step=2)
    assert candidate("cpu_up", "f", cfg, allocation="limit").magnitude == 100
    assert candidate("memory_up", "f", cfg).magnitude == 64
    assert candidate("replica_up", "f", cfg).magnitude == 2
    assert MoPConfig(mode="active").mode == "active"
    for kwargs in (
        {"mode": "execute"},
        {"top_k": 0},
        {"cpu_step_millicores": -1},
        {"temperature": float("nan")},
    ):
        with pytest.raises(ValueError):
            MoPConfig(**kwargs)
    with pytest.raises(ValueError):
        Intervention("cpu_up", "f", 250)


@pytest.mark.parametrize(
    "kind,allocation,expected",
    [
        ("maintain", "request", "feasible"),
        ("replica_up", "request", "feasible"),
        ("replica_down", "request", "feasible"),
        ("cpu_up", "request", "feasible"),
        ("cpu_up", "limit", "feasible"),
        ("cpu_down", "request", "feasible"),
        ("memory_up", "request", "feasible"),
        ("memory_down", "request", "feasible"),
    ],
)
def test_feasibility_known_capacity(state, config, kind, allocation, expected):
    assert (
        check(
            candidate(kind, "frontend", config, allocation=allocation), state, config
        ).status
        == expected
    )


def test_feasibility_bounds_missing_and_capacity(state, config):
    assert (
        check(
            candidate("replica_down", "frontend", config),
            change_service(state, replicas=1),
            config,
        ).status
        == "infeasible"
    )
    assert (
        check(
            candidate("replica_up", "frontend", config),
            change_service(state, replicas=5),
            config,
        ).status
        == "infeasible"
    )
    up = candidate("cpu_up", "frontend", config)
    assert (
        check(up, change_service(state, cpu_request_millicores=None), config).status
        == "unknown"
    )
    assert check(up, replace(state, nodes={}), config).status == "unknown"
    assert (
        check(up, change_service(state, cpu_request_millicores=900), config).status
        == "infeasible"
    )
    node = replace(state.nodes["edge"], cpu_headroom_millicores=100)
    assert (
        check(up, replace(state, nodes={"edge": node}), config).status == "infeasible"
    )
    assert (
        check(up, change_service(state, placement_counts={"edge": 1}), config).status
        == "unknown"
    )
    limit_up = candidate("cpu_up", "frontend", config, allocation="limit")
    assert (
        check(limit_up, state, replace(config, max_cpu_millicores=None)).status
        == "unknown"
    )
    assert (
        check(limit_up, state, replace(config, max_cpu_millicores=1100)).status
        == "infeasible"
    )
    assert (
        check(
            candidate("memory_down", "frontend", config),
            change_service(state, memory_usage_mib=None),
            config,
        ).status
        == "unknown"
    )


def test_requests_and_limit_capacity_are_distinct(state, config):
    node = replace(state.nodes["edge"], cpu_usage_headroom_millicores=None)
    state = replace(state, nodes={"edge": node})
    assert (
        check(candidate("cpu_up", "frontend", config), state, config).status
        == "feasible"
    )
    assert (
        check(
            candidate("cpu_up", "frontend", config, allocation="limit"), state, config
        ).status
        == "unknown"
    )


def test_unit_consistent_costs_and_limit_cost(state, config):
    cfg = CostConfig(
        horizon_hours=2,
        cu_per_core_hour=3,
        cu_per_gib_hour=4,
        lambda_disruption=0,
        lambda_operation=0,
    )
    baseline = estimate(candidate("maintain", "frontend", config), state, cfg)
    assert baseline.total_cu == 2 * 2 * (0.5 * 3 + 0.5 * 4)
    up = estimate(candidate("cpu_up", "frontend", config), state, cfg)
    assert up.total_cu - baseline.total_cu == 2 * 2 * 0.25 * 3
    limit = estimate(
        candidate("cpu_up", "frontend", config, allocation="limit"), state, cfg
    )
    assert limit.resource_cu == baseline.resource_cu
    assert (
        estimate(
            candidate("maintain", "frontend", config),
            change_service(state, memory_request_mib=None),
            cfg,
        ).total_cu
        is None
    )
    with pytest.raises(ValueError):
        CostConfig(cu_per_core_hour=-1)


def test_all_planner_interfaces_and_no_duplicate_dreamer(state, config):
    for planner in [
        DreamerPlanner(),
        ResourcePlanner(config),
        GraphPlanner(config),
        RecoveryPlanner(config),
    ]:
        result = planner.propose(state)
        assert isinstance(result, list)
        assert all(
            isinstance(p, Proposal) and p.planner == planner.planner_id for p in result
        )
    assert DreamerPlanner().propose(state)[0].intervention.kind == "replica_up"
    assert DreamerPlanner().propose(replace(state, dreamer=None)) == []
    assert (
        DreamerPlanner()
        .propose(replace(state, dreamer=DreamerDecision("frontend", 1, 2)))[0]
        .intervention.kind
        == "maintain"
    )


def test_high_utilization_alone_is_not_resource_bottleneck(state, config):
    state = change_service(
        state,
        cpu_throttled_ratio=None,
        memory_pressure=None,
        workload_change_ratio=None,
    )
    assert ResourcePlanner(config).propose(state) == []
    assert DeterministicGate(config).route(state).scores["resource"] == 0


def test_graph_requires_measured_downstream_latency(state, config):
    other = replace(state.services["frontend"], name="backend", p95_latency_ms=None)
    state = replace(
        state,
        services={**state.services, "backend": other},
        dependencies=(("frontend", "backend"),),
        p95_latency_ms=300,
    )
    assert GraphPlanner(config).propose(state) == []
    other = replace(other, p95_latency_ms=220)
    state = replace(state, services={**state.services, "backend": other})
    result = GraphPlanner(config).propose(state)
    assert result[0].intervention.service == "backend"
    assert "not_causal" in result[0].evidence_type
    assert not GraphPlanner(config).propose(replace(state, dependencies=()))
    assert not GraphPlanner(config).propose(replace(state, p95_latency_ms=100))


def test_synthetic_graph_latency_is_ignored(state):
    observation = {
        "metadata": {"services": [{"name": "frontend"}, {"name": "backend"}]},
        "graph": {
            "edges": [
                {
                    "edge_type": "service_call",
                    "source": "service:frontend",
                    "target": "service:backend",
                    "features": [999],
                }
            ]
        },
    }
    parsed = build_state(
        observation, {}, timestamp=1000, experiment_id="x", dreamer=state.dreamer
    )
    assert parsed.dependencies == (("frontend", "backend"),)
    assert parsed.services["backend"].p95_latency_ms is None


@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_deterministic_top_k_and_all(state, config, top_k):
    cfg = replace(config, top_k=top_k)
    route = DeterministicGate(cfg).route(state)
    assert len(route.selected) == top_k
    assert route.selected[0] == "resource"
    assert DeterministicGate(cfg).route(state) == route
    assert set(
        DeterministicGate(replace(cfg, router="all")).route(state).selected
    ) == set(PLANNERS)


def test_evidence_routing_and_recovery_cooldown(state, config):
    state = change_service(state, cpu_throttled_ratio=0, workload_change_ratio=0.6)
    assert DeterministicGate(replace(config, top_k=1)).route(state).selected == (
        "dreamer",
    )
    recent = (RecentIntervention("frontend", "replica_up", 995, False),)
    shadow = replace(state, recent_interventions=recent)
    assert "cooldown" not in RecoveryPlanner(config).propose(shadow)[0].explanation
    executed = replace(
        state, recent_interventions=tuple(replace(r, executed=True) for r in recent)
    )
    assert "cooldown" in RecoveryPlanner(config).propose(executed)[0].explanation
    assert DeterministicGate(replace(config, top_k=1)).route(executed).selected == (
        "recovery",
    )
    oscillating = replace(
        state,
        recent_interventions=(
            RecentIntervention("frontend", "cpu_up", 900, True),
            RecentIntervention("frontend", "cpu_down", 950, True),
            RecentIntervention("frontend", "cpu_up", 960, True),
        ),
    )
    assert "oscillation" in RecoveryPlanner(config).propose(oscillating)[0].explanation
    assert "repeated" in RecoveryPlanner(config).propose(oscillating)[0].explanation
    assert (
        "uncertain"
        in RecoveryPlanner(config)
        .propose(replace(state, p95_latency_ms=None))[0]
        .explanation
    )


def test_learned_gate_unavailable_untrained_and_exception_fallback(state, config):
    cfg = replace(config, router="memory_conditioned")
    for model in (
        None,
        MagicMock(trained=False),
        MagicMock(
            trained=True, estimate=MagicMock(side_effect=RuntimeError("bad model"))
        ),
    ):
        route = MemoryConditionedGate(cfg, model).route(state)
        assert route.selected == DeterministicGate(cfg).route(state).selected
        assert route.fallback_reason


def test_trained_gate_interface_softmax_and_memory(state, config):
    model = MagicMock(trained=True, version="test-gate")
    model.estimate.return_value = [
        PlannerUtilityEstimate(p, 0.9, i * 0.01, 0) for i, p in enumerate(PLANNERS)
    ]
    state = replace(state, retrieved_memory=({"record_id": "experience"},))
    route = MemoryConditionedGate(
        replace(config, router="memory_conditioned"), model
    ).route(state)
    assert route.version == "test-gate" and route.selected == ("dreamer", "resource")
    assert sum(route.weights.values()) == pytest.approx(1)
    model.estimate.assert_called_once_with(state, state.retrieved_memory)


def test_arbiter_deduplicates_preserves_planners_and_minimizes_cost(state, config):
    proposals = [
        proposal("cpu_up"),
        proposal("replica_up", "dreamer"),
        proposal("replica_up", "graph"),
    ]
    arbiter = CostAwareArbiter(config, MockPredictor())
    result = arbiter.select(state, proposals)
    assert result.status == "recommended" and result.recommendation.kind == "cpu_up"
    assert len(result.evaluations) == 2
    assert result.evaluations[1].planners == ("dreamer", "graph")


def test_disruption_prices_can_change_minimum_cost_action(state, config):
    prices = CostConfig()
    prices = replace(prices, disruption_cu={**prices.disruption_cu, "cpu_up": 10.0})
    result = CostAwareArbiter(config, MockPredictor(), prices).select(
        state, [proposal("cpu_up"), proposal("replica_up", "dreamer")]
    )
    assert result.recommendation.kind == "replica_up"


def test_request_and_limit_candidates_are_not_deduplicated_together(state, config):
    result = CostAwareArbiter(config, MockPredictor()).select(
        state,
        [
            proposal("cpu_up", allocation="request"),
            proposal("cpu_up", allocation="limit"),
        ],
    )
    assert len(result.evaluations) == 2


def test_arbiter_rejects_invalid_effects_and_uncertainty(state, config):
    result = CostAwareArbiter(config, MockPredictor({"cpu_up": 190}, std=20)).select(
        state, [proposal("cpu_up")]
    )
    assert result.status == "no_recommendation"
    assert result.evaluations[0].conservative_p95_ms == 230
    for prediction in (
        Prediction(True, float("nan"), predicted_at=1000),
        Prediction(True, 100, predicted_at=1),
        Prediction(True, 100, predicted_at=1001),
        Prediction(True, 100, std_latency_ms=-1, predicted_at=1000),
        Prediction(True, 100, upper_p95_latency_ms=99, predicted_at=1000),
        Prediction(True, 100, predicted_at=1000, metric="service_p95_ms"),
    ):
        mock = MagicMock(
            trained=True, version="test", predict=MagicMock(return_value=prediction)
        )
        assert (
            CostAwareArbiter(config, mock).select(state, [proposal("cpu_up")]).status
            == "no_recommendation"
        )


def test_unavailable_prediction_never_invents_maintain_effect(state, config):
    assert (
        not UnavailablePredictor()
        .predict(state, candidate("maintain", "frontend", config))
        .available
    )
    result = CostAwareArbiter(config).select(state, [proposal("maintain")])
    assert result.status == "no_recommendation"
    assert "prediction_unavailable" in result.evaluations[0].rejection_reasons[0]
    untrained = MagicMock(version="untrained", trained=False)
    assert (
        CostAwareArbiter(config, untrained).select(state, [proposal("maintain")]).status
        == "no_recommendation"
    )
    untrained.predict.assert_not_called()
    assert (
        CostAwareArbiter(config, MockPredictor())
        .select(replace(state, sla_threshold_ms=None), [proposal("maintain")])
        .status
        == "no_recommendation"
    )


def test_arbiter_infeasible_not_predicted_and_latency_only(state, config):
    model = MagicMock(trained=True, version="test")
    result = CostAwareArbiter(config, model).select(
        change_service(state, replicas=5), [proposal("replica_up")]
    )
    assert result.status == "no_recommendation"
    model.predict.assert_not_called()
    cfg = replace(config, arbitration="latency_only")
    result = CostAwareArbiter(
        cfg, MockPredictor({"replica_up": 50, "cpu_up": 90})
    ).select(state, [proposal("replica_up"), proposal("cpu_up")])
    assert result.recommendation.kind == "replica_up"


def test_memory_shadow_failed_successful_and_reload(state, config, tmp_path):
    memory = InterventionMemory(tmp_path / "interventions.jsonl")
    evaluation = (
        CostAwareArbiter(config).select(state, [proposal("maintain")]).evaluations[0]
    )
    record_id = memory.record_proposal(state, evaluation)
    found = memory.retrieve(state)
    assert found[0]["success"] is None and found[0]["actual_outcome"] is None
    assert memory.planner_statistics()["resource"]["measured_trials"] == 0
    with pytest.raises(ValueError):
        memory.record_outcome(
            record_id,
            MeasuredOutcome("m", 1001, 120),
            execution_id="external",
            success=True,
        )
    for success in (True, False):
        experience = InterventionExperience(
            f"real-{success}",
            999,
            "measured-exp",
            serializable(state),
            ("resource",),
            serializable(evaluation.intervention),
            asdict(Prediction(True, 100)),
            None,
            serializable(evaluation.cost),
            executed=True,
            execution_id=f"exec-{success}",
            shadow_mode=False,
        )
        memory.append(experience)
        memory.record_outcome(
            experience.record_id,
            MeasuredOutcome("measurement", 1001, 120),
            execution_id=experience.execution_id,
            success=success,
        )
    assert memory.planner_statistics()["resource"] == {
        "proposals": 3,
        "measured_trials": 2,
        "successes": 1,
        "failures": 1,
    }
    reloaded = InterventionMemory(memory.path)
    assert reloaded.planner_statistics() == memory.planner_statistics()
    assert (
        reloaded.retrieve(replace(state, timestamp=1002), 5)[1]["prediction_error_ms"]
        == 20
    )
    assert all(r["actual_outcome"] is None for r in reloaded.retrieve(state, 5))
    assert not (tmp_path / "memory.json").exists()


def test_memory_missing_features_and_bounded_capacity(state, config, tmp_path):
    memory = InterventionMemory(tmp_path / "memory.jsonl", capacity=2)
    evaluation = (
        CostAwareArbiter(config).select(state, [proposal("maintain")]).evaluations[0]
    )
    for _ in range(4):
        memory.record_proposal(state, evaluation)
    assert len(memory.retrieve(state, 10)) == 2
    missing = change_service(
        state,
        cpu_utilization_pct=None,
        memory_utilization_pct=None,
        replicas=None,
        request_rate_rps=None,
        p95_latency_ms=None,
    )
    assert memory.retrieve(missing) == []


def test_logging_distinguishes_hypotheses_predictions_and_measurements(
    state, config, tmp_path
):
    record = MixtureOrchestrator(config).evaluate(state)
    logger = InterventionLogger(tmp_path / "mop" / "decisions.jsonl")
    logger.write(record)
    logger.write({"test": float("nan")})
    lines = [json.loads(line) for line in logger.path.read_text().splitlines()]
    assert len(lines) == 2 and lines[1]["test"] is None
    data = lines[0]
    assert data["shadow_mode"] is True and data["actual_outcome"] is None
    assert data["arbitration"]["status"] == "no_recommendation"
    for key in (
        "routing",
        "proposals",
        "planner_execution_ms",
        "predictor_version",
        "gate_version",
        "missing_telemetry",
    ):
        assert key in data


def test_hypotheses_require_actual_matching_telemetry(state, config):
    raw = {
        "suspected_bottleneck": "cpu_throttling",
        "affected_service": "frontend",
        "supporting_telemetry_evidence": [
            {"service": "frontend", "metric": "cpu_throttled_ratio", "value": 0.2}
        ],
        "recommended_planners": ["resource"],
        "explanation": "Measured throttling",
    }
    valid = validate_hypotheses([raw], state.services)
    assert len(valid) == 1 and valid[0].source == "llm_hypothesis"
    bad = {
        **raw,
        "supporting_telemetry_evidence": [
            {"service": "frontend", "metric": "cpu_throttled_ratio", "value": 0.8}
        ],
    }
    assert not validate_hypotheses([bad], state.services)
    assert not validate_hypotheses(
        [{**raw, "recommended_planners": ["execute"]}], state.services
    )
    assisted = DeterministicGate(replace(config, llm_assisted=True)).route(
        replace(state, hypotheses=valid)
    )
    assert assisted.scores["resource"] == 4.5
    assert (
        DeterministicGate(config)
        .route(replace(state, hypotheses=valid))
        .scores["resource"]
        == 4
    )


def test_optional_llm_extension_keeps_guidance_and_fallback(state, monkeypatch):
    from papers.memoir.config import MemoirConfig
    from papers.memoir.llm_supervisor import LLMSupervisor

    supervisor = LLMSupervisor(MemoirConfig(mop_enabled=True, mop_llm_hypotheses=True))
    response = {
        "imin": 1,
        "imax": 4,
        "omega_lat": 0.4,
        "omega_res": 0.3,
        "omega_stab": 0.3,
        "bottleneck_hypotheses": "invalid optional payload",
    }
    monkeypatch.setattr(supervisor, "_chat", lambda *args: json.dumps(response))
    guidance = supervisor.generate(
        {
            "service": {},
            "intervention_telemetry": {
                "services": [asdict(state.services["frontend"])]
            },
        }
    )
    assert guidance.source == "llm" and guidance.as_vector() == [1, 4, 0.4, 0.3, 0.3]
    assert supervisor.bottleneck_hypotheses == []
    monkeypatch.setattr(
        supervisor, "_chat", MagicMock(side_effect=RuntimeError("offline"))
    )
    assert supervisor.generate({"service": {}}).source == "fallback"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "controller,enabled",
    [("memoir", False), ("memoir", True), ("hpa", True), ("dueling_ddqn", True)],
)
async def test_manager_metadata_is_additive_and_memoir_only(
    tmp_path, monkeypatch, controller, enabled
):
    from controllers.manager import ControllerManager
    from storage.controller_io import ControllerStorage

    monkeypatch.setenv("CEB_MEMOIR_MOP_ENABLED", str(enabled).lower())
    encoder = MagicMock()
    encoder.build_graph.return_value.to_dict.return_value = {
        "edges": [
            {
                "edge_type": "service_call",
                "source": "service:frontend",
                "target": "service:backend",
                "features": [999],
            }
        ]
    }
    manager = ControllerManager(
        storage=ControllerStorage(tmp_path),
        executor=MagicMock(),
        observation_encoder=encoder,
    )
    manager.selected_id = controller
    obs = await manager._build_observation(
        {
            "observation_type": "raw",
            "target_services": ["frontend"],
            "mop_sla_threshold_ms": 200,
        },
        {
            "source": "kubernetes",
            "metrics_source": "none",
            "services": [{"service": "frontend", "running_pods": 2}],
        },
        {},
        {"success_pct": 99},
        {"p95_ms": 80, "source": "unavailable", "available": False},
        {},
    )
    metadata = obs.observation["metadata"]
    assert ("mop" in metadata) == (enabled and controller == "memoir")
    assert metadata["services"][0]["running_pods"] == 2
    assert metadata["sla"] == {"p95_latency_ms": 80, "success_rate": 99}
    if "mop" in metadata:
        assert metadata["mop"]["dependencies"] == [["frontend", "backend"]]
        assert metadata["mop"]["p95_latency_ms"] is None
        assert metadata["mop"]["sla_threshold_ms"] == 200


def test_request_increase_and_limit_increase_are_distinct_proposals(state, config):
    state = change_service(state, cpu_usage_millicores=700)
    proposals = ResourcePlanner(config).propose(state)
    cpu_up = [p.intervention for p in proposals if p.intervention.kind == "cpu_up"]
    assert {a.allocation for a in cpu_up} == {"request", "limit"}


def test_arbiter_handles_predictor_exceptions_and_unknown_costs(state, config):
    broken = MagicMock(
        version="test",
        trained=True,
        predict=MagicMock(side_effect=RuntimeError("offline")),
    )
    result = CostAwareArbiter(config, broken).select(state, [proposal("maintain")])
    assert "predictor_error" in result.evaluations[0].prediction.reason
    missing_cost = change_service(state, memory_request_mib=None)
    result = CostAwareArbiter(config, MockPredictor()).select(
        missing_cost, [proposal("maintain")]
    )
    assert any("cost_unknown" in r for r in result.evaluations[0].rejection_reasons)


def test_invalid_prediction_object_is_rejected_per_candidate(state, config):
    invalid = MagicMock(
        version="invalid",
        trained=True,
        predict=MagicMock(return_value={"p95_latency_ms": 100}),
    )
    result = CostAwareArbiter(config, invalid).select(state, [proposal("maintain")])
    assert result.status == "no_recommendation"
    assert "predictor_error" in result.evaluations[0].prediction.reason


@pytest.mark.asyncio
async def test_controller_api_paths_with_async_asgi_transport(tmp_path, monkeypatch):
    """Exercise GUI API paths without the environment's broken threaded TestClient."""
    import httpx
    from fastapi import APIRouter
    import api.gui.app as gui
    import api.gui.controller_routes as routes
    from controllers.manager import ControllerManager
    from storage.controller_io import ControllerStorage
    from telemetry.collectors.collector import TelemetryCollector
    from telemetry.collectors.workload_view import ClusterWorkloadInspector

    manager = ControllerManager(
        storage=ControllerStorage(tmp_path), executor=MagicMock()
    )
    monkeypatch.setattr(routes, "_manager", manager)
    monkeypatch.setattr(routes, "_router", APIRouter(prefix="/api/controllers"))
    for name in ("_gui_app", "_dashboard", "_runner", "_workload_inspector"):
        monkeypatch.setattr(gui, name, getattr(gui, name))
    monkeypatch.setattr(gui, "DatasetService", MagicMock())
    monkeypatch.setattr(TelemetryCollector, "collect_all", AsyncMock(return_value={}))
    monkeypatch.setattr(
        ClusterWorkloadInspector,
        "get_workload_snapshot",
        AsyncMock(return_value={"services": [], "pods": [], "cluster_nodes": []}),
    )
    app = gui.create_gui_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/controllers/catalog")
        assert response.status_code == 200 and len(response.json()["controllers"]) >= 5
        response = await client.post(
            "/api/controllers/select", json={"controller_id": "ppo"}
        )
        assert response.status_code == 200
        response = await client.put(
            "/api/controllers/config/ppo", json={"min_replicas": 2}
        )
        assert response.json()["config"]["min_replicas"] == 2
        response = await client.post("/api/controllers/validate")
        assert response.json()["valid"] is True
        response = await client.get("/api/dashboard/snapshot")
        assert response.status_code == 200 and "controllers" in response.json()
        response = await client.put(
            "/api/controllers/config/memoir",
            json={"mop_enabled": True, "mop_sla_threshold_ms": 200},
        )
        assert response.json()["config"]["mop_sla_threshold_ms"] == 200
        assert response.json()["config"]["mop_enabled"] is True
        response = await client.put(
            "/api/controllers/config/memoir", json={"mop_sla_threshold_ms": -1}
        )
        assert response.status_code == 422
    manager.executor.apply.assert_not_called()


def test_real_shadow_pipeline_persists_separate_memory(state, config, tmp_path):
    runner = ShadowRunner(config, tmp_path)
    observation = {
        "metadata": {
            "mop": {
                "services": [asdict(state.services["frontend"])],
                "nodes": [asdict(state.nodes["edge"])],
                "p95_latency_ms": 150,
                "sla_threshold_ms": 200,
                "recent_interventions": [],
            }
        }
    }
    try:
        assert runner.submit(
            observation,
            {},
            experiment_id="smoke",
            timestamp=1000,
            dreamer=state.dreamer,
        )
        deadline = time.monotonic() + 3
        while not runner.logger.path.exists() and time.monotonic() < deadline:
            threading.Event().wait(0.01)
        record = json.loads(runner.logger.path.read_text())
        assert record["arbitration"]["status"] == "no_recommendation"
        assert record["predictor_version"] == "unavailable-v1"
        assert record["executed_by_mop"] is False
        memory = InterventionMemory(tmp_path / "mop/intervention_memory.jsonl")
        assert memory.planner_statistics()["dreamer"]["measured_trials"] == 0
        assert not (tmp_path / "memory.json").exists()
        assert not (tmp_path / "checkpoint.pt").exists()
    finally:
        runner.close()


def test_planner_exceptions_are_isolated(state, config):
    broken = MagicMock(
        planner_id="resource", propose=MagicMock(side_effect=RuntimeError("broken"))
    )
    record = MixtureOrchestrator(config, planners=[broken, DreamerPlanner()]).evaluate(
        state
    )
    assert "resource" in record["planner_errors"]
    assert any(p.planner == "dreamer" for p in record["proposals"])


def test_shadow_worker_bounded_nonblocking_and_snapshot_isolated(
    state, config, tmp_path
):
    entered, release, completed = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    captured = []

    class SlowOrchestrator:
        def evaluate(self, shared):
            entered.set()
            release.wait(5)
            captured.append(shared)
            completed.set()
            return {"total_mop_ms": 0}

    runner = ShadowRunner(
        replace(config, queue_capacity=1), tmp_path, orchestrator=SlowOrchestrator()
    )
    observation = {"metadata": {"services": [{"name": "frontend", "running_pods": 2}]}}

    def submit():
        return runner.submit(
            observation, {}, experiment_id="x", timestamp=1000, dreamer=state.dreamer
        )

    try:
        assert submit() and entered.wait(2)
        assert submit()
        started = time.perf_counter()
        assert not submit()
        assert time.perf_counter() - started < 0.5
        observation["metadata"]["services"][0]["running_pods"] = 99
        assert runner.dropped == 1
        release.set()
        assert completed.wait(2)
        assert captured[0].services["frontend"].replicas == 2
    finally:
        release.set()
        runner.close()


def test_shadow_worker_logs_pipeline_errors(state, config, tmp_path):
    failed = MagicMock(evaluate=MagicMock(side_effect=RuntimeError("test failure")))
    runner = ShadowRunner(config, tmp_path, orchestrator=failed)
    try:
        assert runner.submit(
            {}, {}, experiment_id="x", timestamp=1000, dreamer=state.dreamer
        )
        deadline = time.monotonic() + 3
        while runner.failures == 0 and time.monotonic() < deadline:
            threading.Event().wait(0.01)
        assert runner.failures == 1
        deadline = time.monotonic() + 3
        while not runner.logger.path.exists() and time.monotonic() < deadline:
            threading.Event().wait(0.01)
        data = json.loads(runner.logger.path.read_text())
        assert data["event"] == "shadow_error" and data["experiment_id"] == "x"
    finally:
        runner.close()


@pytest.fixture
def server_factory(monkeypatch, tmp_path):
    modules = []

    def create(enabled):
        monkeypatch.setenv("CEB_MEMOIR_DATA", str(tmp_path / f"server-{len(modules)}"))
        monkeypatch.setenv("CEB_MEMOIR_MOP_ENABLED", str(enabled).lower())
        monkeypatch.setenv("CEB_MEMOIR_MOP_MODE", "shadow")
        monkeypatch.setenv("CEB_MEMOIR_MOP_ROUTER", "deterministic")
        np.random.seed(42)
        torch.manual_seed(42)
        name = f"memoir_mop_test_server_{len(modules)}"
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).parents[1] / "papers/memoir/server.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        atexit.unregister(module._save_all)
        modules.append(module)
        monkeypatch.setattr(module, "_save_all", lambda: None)
        monkeypatch.setattr(
            module._supervisor,
            "maybe_refresh",
            lambda *args, **kw: module.StrategicGuidance(imax=5),
        )
        return module

    yield create
    for module in modules:
        if module._mop_runner:
            module._mop_runner.close()
            atexit.unregister(module._mop_runner.close)
        sys.modules.pop(module.__name__, None)


def run_legacy(server, count=44):
    responses = []
    for step in range(count):
        request = server.ActRequest(
            observation={
                "metadata": {
                    "services": [
                        {
                            "name": "frontend",
                            "running_pods": 2,
                            "cpu_pct": 70,
                            "memory_pct": 40,
                        }
                    ],
                    "sla": {"p95_latency_ms": 100, "success_rate_pct": 99},
                }
            },
            action_space={"min_replicas": 1, "max_replicas": 5},
        )
        response = server.act(request)
        response["metadata"].pop("timestamp")
        response["metadata"].pop("timings_ms")
        responses.append(response)
    weights = {
        name: {
            k: v.clone()
            for k, v in getattr(server._controller, name).state_dict().items()
        }
        for name in ("repr", "transition", "reward_model", "actor")
    }
    return responses, weights


@pytest.mark.parametrize("selector", ["predictor", "decisions"])
def test_feature_disabled_and_shadow_preserve_real_dreamer_decisions_and_training(
    server_factory,
    monkeypatch,
    selector,
):
    monkeypatch.setenv("CEB_MEMOIR_MOP_SELECTOR", selector)
    disabled = server_factory(False)
    assert disabled._mop_runner is None
    expected, expected_weights = run_legacy(disabled)
    assert all("mop" not in response["metadata"] for response in expected)
    enabled = server_factory(True)
    actual, actual_weights = run_legacy(enabled)
    for response in actual:
        assert response["metadata"].pop("mop") == {
            "mode": "shadow", "executed_by_mop": False,
        }
    assert actual == expected
    assert enabled._controller.steps == disabled._controller.steps == 44
    assert len(enabled._controller.replay) == len(disabled._controller.replay) == 43
    for module, weights in expected_weights.items():
        for key, value in weights.items():
            assert torch.equal(value, actual_weights[module][key]), (module, key)
    assert enabled._controller.obs_dim == 21
    assert enabled.health()["action_dim"] == 3


def test_submit_exception_does_not_change_response(server_factory, monkeypatch):
    server = server_factory(False)
    runner = MagicMock(submit=MagicMock(side_effect=RuntimeError("shadow failure")))
    monkeypatch.setattr(server, "_mop_runner", runner)
    responses, _ = run_legacy(server, 1)
    assert responses[0]["action"] in {"maintain", "scale_up", "scale_down"}
    assert "mop" not in responses[0]


def test_decisions_request_does_not_block_act(server_factory, monkeypatch, state):
    import asyncio
    from papers.memoir.intervention.mixture import decisions

    entered, release = threading.Event(), threading.Event()

    class SlowTransport:
        async def create(self, payload, **kwargs):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            return {
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "type": "refusal",
                        "name": decisions.QUESTION,
                    }
                ],
            }

    cfg = MoPConfig(enabled=True, selector="decisions")
    api = decisions.DecisionsSelector(
        cfg,
        transport=SlowTransport(),
        key_provider=lambda: "test-key",
    )
    monkeypatch.setenv("CEB_MEMOIR_MOP_SELECTOR", "decisions")
    monkeypatch.setattr(decisions, "DecisionsSelector", lambda config: api)
    server = server_factory(True)
    request = server.ActRequest(
        observation={
            "metadata": {
                "services": [{"name": "frontend", "running_pods": 2}],
                "sla": {"p95_latency_ms": 150},
                "mop": {
                    "services": [asdict(state.services["frontend"])],
                    "nodes": [asdict(state.nodes["edge"])],
                    "p95_latency_ms": 150,
                    "sla_threshold_ms": 200,
                    "recent_interventions": [],
                },
            }
        },
        action_space={"min_replicas": 1, "max_replicas": 5},
    )
    try:
        first = server.act(request)
        assert first["action"] in {"maintain", "scale_up", "scale_down"}
        assert entered.wait(2)
        start = time.perf_counter()
        second = server.act(request)
        assert time.perf_counter() - start < 1
        assert second["action"] in {"maintain", "scale_up", "scale_down"}
        assert server._controller.steps == 2
        assert not release.is_set()
    finally:
        release.set()
        server._mop_runner.close()
        server._mop_runner._worker.join(timeout=2)


@pytest.mark.parametrize(
    "variant",
    [
        "original",
        "static",
        "all_planners",
        "learned",
        "memory_conditioned",
        "llm_assisted",
    ],
)
def test_experiment_interfaces_do_not_claim_measurements(variant):
    cfg = experiment_config(variant, top_k=1, arbitration="latency_only")
    assert cfg.mode == "shadow"
    assert ExperimentMetrics().planner_selection_regret is None
    assert ExperimentMetrics().counterfactual_prediction_error_ms is None
