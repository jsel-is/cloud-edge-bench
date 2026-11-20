"""Documented Decisions wire format, evidence boundaries and shadow isolation."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import asdict, replace
from unittest.mock import MagicMock

import httpx
import pytest

from papers.memoir.intervention.costs import EstimatedCost
from papers.memoir.intervention.experiments import experiment_config
from papers.memoir.intervention.logger import serializable
from papers.memoir.intervention.mixture.arbiter import CostAwareArbiter
from papers.memoir.intervention.mixture.decisions import (
    ENDPOINT,
    QUESTION,
    DecisionsSelector,
    HTTPDecisionsTransport,
)
from papers.memoir.intervention.mixture.memory import InterventionMemory
from papers.memoir.intervention.mixture.orchestrator import (
    MixtureOrchestrator,
    ShadowRunner,
)
from papers.memoir.intervention.schema import (
    DreamerDecision,
    Intervention,
    InterventionState,
    MoPConfig,
    NodeState,
    Proposal,
    ServiceState,
)


@pytest.fixture
def config():
    return MoPConfig(enabled=True, selector="decisions")


@pytest.fixture
def state():
    return InterventionState(
        1000,
        "api-test",
        "frontend",
        {
            "frontend": ServiceState(
                "frontend",
                replicas=2,
                min_replicas=1,
                max_replicas=3,
                cpu_request_millicores=100,
                memory_request_mib=128,
                eligible_nodes=("n",),
            )
        },
        {"n": NodeState("n", 8000, 8192, 4000, 4096)},
        p95_latency_ms=250,
        sla_threshold_ms=200,
        dreamer=DreamerDecision("frontend", 2, 3),
        observed_at=999,
    )


def proposals():
    return [
        Proposal(
            "dreamer", Intervention("replica_up", "frontend", 1), "observed policy"
        ),
        Proposal("recovery", Intervention("maintain", "frontend"), "cooldown"),
        Proposal(
            "graph", Intervention("replica_up", "frontend", 1), "structural evidence"
        ),
    ]


def response(choice="c0", *, confidence=0.9, values=("c0", "c1", "abstain")):
    others = len(values) - 1
    return {
        "model": "gpt-6-luna",
        "answers": [
            {
                "type": "choice",
                "name": QUESTION,
                "choice": choice,
                "confidence": confidence,
                "probabilities": [
                    {"value": v, "probability": 0.9 if v == choice else 0.1 / others}
                    for v in values
                ],
            }
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 0,
            "total_tokens": 100,
            "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 0},
        },
    }


def selector(config, handler=None, **kwargs):
    calls = []

    def handle(request):
        calls.append(request)
        if handler is not None:
            return handler(request)
        return httpx.Response(200, json=response())

    transport = HTTPDecisionsTransport(httpx.MockTransport(handle))
    return DecisionsSelector(
        config,
        transport=transport,
        key_provider=lambda: "test-secret",
        clock=lambda: 1000,
        **kwargs,
    ), calls


def evaluate(state, config):
    return CostAwareArbiter(config).select(state, proposals()).evaluations


def test_documented_rest_choice_with_feasible_deduplicated_candidates(config, state):
    api, calls = selector(config)
    result = api.select(state, evaluate(state, config))
    assert result.status == "shadow_recommended"
    assert result.recommendation == Intervention("replica_up", "frontend", 1)
    assert result.planners == ("dreamer", "graph")
    assert result.sla_effectiveness_verified is False
    assert result.actual_outcome is None and result.executed is False
    assert result.billed_cost_usd is None
    assert result.usage["input_tokens_details"]["cached_tokens"] == 20
    request = calls[0]
    assert str(request.url) == ENDPOINT and request.method == "POST"
    assert request.headers["authorization"] == "Bearer test-secret"
    payload = json.loads(request.content)
    assert payload["model"] == "gpt-6-luna"
    question = payload["questions"][0]
    assert question["name"] == QUESTION and question["type"] == "choice"
    assert [c["value"] for c in question["choices"]] == ["c0", "c1", "abstain"]
    data = payload["input"][0]["content"][0]
    assert data["type"] == "input_json"
    assert data["data"]["state"]["p95_latency_ms"] == 250
    assert (
        data["data"]["candidate_interventions"][0]["latency_prediction"]["available"]
        is False
    )
    assert "test-secret" not in json.dumps(serializable(result))


@pytest.mark.parametrize("success", [True, False])
def test_memory_uses_measured_success_and_failure_but_not_shadow_labels(
    config, state, success
):
    measured = {
        "record_id": "verified",
        "timestamp": 900,
        "executed": True,
        "shadow_mode": False,
        "success": success,
        "actual_outcome": {
            "measurement_id": "m",
            "timestamp": 950,
            "p95_latency_ms": 180,
        },
    }
    shadow = {**measured, "record_id": "shadow", "shadow_mode": True}
    future = {**measured, "record_id": "future", "timestamp": 1001}
    future_outcome = {
        **measured,
        "record_id": "future-outcome",
        "actual_outcome": {"measurement_id": "later", "timestamp": 1001},
    }
    api, calls = selector(config)
    api.select(
        replace(state, retrieved_memory=(measured, shadow, future, future_outcome)),
        evaluate(state, config),
    )
    memory = json.loads(calls[0].content)["input"][0]["content"][0]["data"][
        "retrieved_memory"
    ]
    assert len(memory) == 3
    assert memory[0]["success"] is success
    assert memory[0]["outcome_evidence"] == "measured_execution"
    assert memory[1]["actual_outcome"] is None and memory[1]["success"] is None
    assert memory[2]["actual_outcome"] is None and memory[2]["success"] is None


def test_memory_disabled_sends_no_experiences(config, state):
    config = replace(config, memory_enabled=False)
    api, calls = selector(config)
    api.select(
        replace(state, retrieved_memory=({"timestamp": 900},)), evaluate(state, config)
    )
    assert (
        json.loads(calls[0].content)["input"][0]["content"][0]["data"][
            "retrieved_memory"
        ]
        == []
    )


def test_only_known_feasibility_and_cost_are_sent(config, state):
    evaluated = evaluate(state, config)
    unknown = replace(
        evaluated[0], cost=EstimatedCost(None, None, None, None, "missing")
    )
    api, calls = selector(
        config, lambda _: httpx.Response(200, json=response(values=("c0", "abstain")))
    )
    result = api.select(state, [unknown, evaluated[1]])
    assert result.recommendation.kind == "maintain"
    assert len(result.candidates) == 1
    limited = replace(
        state,
        services={"frontend": replace(state.services["frontend"], max_replicas=2)},
    )
    limited_evaluations = evaluate(limited, config)
    assert limited_evaluations[0].feasibility.status == "infeasible"
    api, calls = selector(
        config, lambda _: httpx.Response(200, json=response(values=("c0", "abstain")))
    )
    assert api.select(limited, limited_evaluations).recommendation.kind == "maintain"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"p95_latency_ms": None}, "missing_required_telemetry"),
        ({"sla_threshold_ms": None}, "missing_required_telemetry"),
        ({"timestamp": 900}, "stale_or_invalid_state"),
        ({"observed_at": 900}, "stale_or_invalid_state"),
        ({"timestamp": 1001}, "stale_or_invalid_state"),
    ],
)
def test_missing_or_stale_telemetry_never_calls_api(config, state, change, reason):
    api, calls = selector(config)
    result = api.select(replace(state, **change), evaluate(state, config))
    assert result.reason == reason and not result.request_attempted and not calls


def test_no_candidates_and_missing_key_abstain_without_network(config, state):
    api, calls = selector(config)
    assert api.select(state, []).reason == "no_feasible_candidates_with_known_cost"
    api.key_provider = lambda: None
    assert api.select(state, evaluate(state, config)).reason == "api_key_unavailable"
    assert not calls


def test_rate_limit_and_no_cached_recommendation(config, state):
    now = [0.0]
    api, calls = selector(config, monotonic=lambda: now[0])
    evaluated = evaluate(state, config)
    assert api.select(state, evaluated).status == "shadow_recommended"
    limited = api.select(state, evaluated)
    assert (
        limited.reason == "request_interval_not_elapsed"
        and limited.recommendation is None
    )
    now[0] = config.decisions_interval_seconds
    assert api.select(state, evaluated).status == "shadow_recommended"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "bound,value,reason",
    [
        ("decisions_max_input_bytes", 100, "input_limit_exceeded"),
        ("decisions_max_candidates", 1, "candidate_limit_exceeded"),
    ],
)
def test_request_size_and_candidate_bounds(config, state, bound, value, reason):
    config = replace(config, **{bound: value})
    api, calls = selector(config)
    assert api.select(state, evaluate(state, config)).reason == reason
    assert not calls


@pytest.mark.parametrize("status", [302, 401, 429, 500])
def test_http_failures_abstain_without_retry_or_secret_logging(config, state, status):
    api, calls = selector(
        config,
        lambda _: httpx.Response(
            status, text="test-secret", headers={"location": "https://other.example"}
        ),
    )
    result = api.select(state, evaluate(state, config))
    assert result.reason == f"http_status_{status}"
    assert len(calls) == 1 and result.request_attempted
    assert "test-secret" not in json.dumps(serializable(result))


@pytest.mark.parametrize(
    "content,reason",
    [
        (b"broken-json", "invalid_response_json"),
        (b"[]", "invalid_response_object"),
        (b" " * 100, "response_too_large"),
    ],
)
def test_response_size_and_json_limits(config, state, content, reason):
    config = replace(config, decisions_max_response_bytes=50)
    api, _ = selector(config, lambda _: httpx.Response(200, content=content))
    assert api.select(state, evaluate(state, config)).reason == reason


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (lambda r: r.update(model="wrong"), "response_model_mismatch"),
        (lambda r: r.update(answers=[]), "invalid_answers"),
        (lambda r: r["answers"][0].update(name="wrong"), "answer_name_mismatch"),
        (lambda r: r["answers"][0].update(type="refusal"), "api_refusal"),
        (lambda r: r["answers"][0].update(type="score"), "invalid_answer_type"),
        (
            lambda r: r["answers"][0].update(choice="cpu_up"),
            "choice_outside_candidate_set",
        ),
        (lambda r: r["answers"][0].update(choice=True), "choice_outside_candidate_set"),
        (lambda r: r["answers"][0].update(confidence=2), "invalid_confidence"),
        (lambda r: r["answers"][0].update(confidence=True), "invalid_confidence"),
        (lambda r: r["answers"][0].update(probabilities=[]), "invalid_probabilities"),
        (
            lambda r: r["answers"][0]["probabilities"].append(
                {"value": "c0", "probability": 0}
            ),
            "invalid_probabilities",
        ),
        (
            lambda r: r["answers"][0]["probabilities"][0].update(
                probability=float("nan")
            ),
            "invalid_probabilities",
        ),
    ],
)
def test_invalid_and_refused_answers_abstain(config, state, mutation, reason):
    data = response()
    mutation(data)
    # Transport fake permits NaN to reach parser, which must reject it.
    api, _ = selector(
        config, lambda _: httpx.Response(200, content=json.dumps(data).encode())
    )
    result = api.select(state, evaluate(state, config))
    assert result.status == "no_recommendation" and result.reason == reason


def test_abstain_and_experimental_confidence_threshold(config, state):
    api, _ = selector(config, lambda _: httpx.Response(200, json=response("abstain")))
    assert api.select(state, evaluate(state, config)).reason == "model_abstained"
    api, _ = selector(replace(config, decisions_min_confidence=0.95))
    assert (
        api.select(state, evaluate(state, config)).reason
        == "below_experimental_confidence_threshold"
    )


def test_total_request_deadline_and_late_state_rejection(config, state):
    class Slow:
        async def create(self, *args, **kwargs):
            await asyncio.sleep(10)

    api = DecisionsSelector(
        replace(config, decisions_timeout_seconds=0.02),
        transport=Slow(),
        key_provider=lambda: "test",
        clock=lambda: 1000,
    )
    start = time.perf_counter()
    assert api.select(state, evaluate(state, config)).reason == "api_timeout"
    assert time.perf_counter() - start < 1
    now = [1000]

    def delayed(_):
        now[0] = 1100
        return httpx.Response(200, json=response())

    api, _ = selector(config, delayed)
    api.clock = lambda: now[0]
    assert (
        api.select(state, evaluate(state, config)).reason
        == "state_expired_during_request"
    )


def test_integration_keeps_strict_arbiter_and_shadow_memory_separate(
    config, state, tmp_path
):
    api, _ = selector(
        config, lambda _: httpx.Response(200, json=response(values=("c0", "abstain")))
    )
    memory = InterventionMemory(tmp_path / "experiences.jsonl")
    result = MixtureOrchestrator(
        config, memory=memory, decisions_selector=api
    ).evaluate(state)
    assert result["selection"].status == "shadow_recommended"
    assert result["arbitration"].status == "no_recommendation"
    assert result["predictor_version"] == "unavailable-v1"
    assert result["executed_by_mop"] is False and result["actual_outcome"] is None
    assert state.dreamer.desired_replicas == 3
    stored = [json.loads(line) for line in memory.path.read_text().splitlines()]
    assert stored and all(
        r["success"] is None and r["actual_outcome"] is None and not r["executed"]
        for r in stored
    )
    assert any(r["selection_judgment"]["selected"] for r in stored)
    assert all(
        r["selection_judgment"]["evidence_type"] == "unvalidated_model_judgment"
        for r in stored
    )


def test_selector_exception_is_isolated_and_default_never_calls_api(config, state):
    broken = MagicMock(select=MagicMock(side_effect=RuntimeError("secret")))
    result = MixtureOrchestrator(config, decisions_selector=broken).evaluate(state)
    assert result["selection"].reason == "selector_error"
    assert "secret" not in json.dumps(serializable(result))
    result = MixtureOrchestrator(
        replace(config, selector="predictor"), decisions_selector=broken
    ).evaluate(state)
    assert "selection" not in result
    assert broken.select.call_count == 1


def test_slow_api_does_not_block_submit_or_create_unbounded_workers(
    config, state, tmp_path
):
    entered, release = threading.Event(), threading.Event()

    class Slow:
        async def create(self, payload, **kwargs):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            return response(
                values=tuple(c["value"] for c in payload["questions"][0]["choices"])
            )

    api = DecisionsSelector(
        config, transport=Slow(), key_provider=lambda: "test", clock=lambda: 1000
    )
    config = replace(config, queue_capacity=1)
    orchestrator = MixtureOrchestrator(config, decisions_selector=api)
    runner = ShadowRunner(config, tmp_path, orchestrator=orchestrator)
    observation = {
        "metadata": {
            "mop": {
                "services": [asdict(state.services["frontend"])],
                "nodes": [asdict(state.nodes["n"])],
                "p95_latency_ms": 250,
                "sla_threshold_ms": 200,
            }
        }
    }

    def submit():
        return runner.submit(
            observation, {}, experiment_id="test", timestamp=1000, dreamer=state.dreamer
        )

    try:
        assert submit() and entered.wait(2)
        start = time.perf_counter()
        assert submit() and not submit()
        assert time.perf_counter() - start < 0.5
        release.set()
        deadline = time.monotonic() + 2
        while runner._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
        logs = [
            json.loads(line) for line in runner.logger.path.read_text().splitlines()
        ]
        assert logs[0]["selection"]["status"] == "shadow_recommended"
        assert all(r["executed_by_mop"] is False for r in logs)
        assert runner.dropped == 1 and runner.failures == 0
    finally:
        release.set()
        runner.close()


def test_config_environment_and_experiment_variant(monkeypatch):
    monkeypatch.setenv("CEB_MEMOIR_MOP_SELECTOR", "decisions")
    monkeypatch.setenv("CEB_MEMOIR_MOP_DECISIONS_TIMEOUT_SECONDS", "2")
    monkeypatch.setenv("CEB_MEMOIR_MOP_DECISIONS_INTERVAL_SECONDS", "10")
    assert MoPConfig.from_env().selector == "decisions"
    assert MoPConfig.from_env().decisions_timeout_seconds == 2
    assert MoPConfig.from_env().decisions_interval_seconds == 10
    assert experiment_config("decisions").selector == "decisions"
    for values in (
        {"selector": "live"},
        {"decisions_timeout_seconds": 0},
        {"decisions_interval_seconds": -1},
        {"decisions_max_input_bytes": 0},
        {"decisions_min_confidence": 2},
        {"decisions_model": ""},
    ):
        with pytest.raises(ValueError):
            MoPConfig(**values)
