"""Verified baseline data acquisition, outcome attribution and model readiness."""

import json
import time
from dataclasses import asdict, replace
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest
from kubernetes import client

from papers.memoir.intervention.acquisition import (
    CompleteObservationCollector,
    KubernetesResources,
    container_allocation,
    quantity,
)
from papers.memoir.intervention.collection import OutcomeCollectionRunner
from papers.memoir.intervention.outcomes import (
    ExecutionAcknowledgement,
    VerifiedOutcomeRecorder,
)
from papers.memoir.intervention.replica_predictor import (
    ReplicaOutcomePredictor,
    sample_from_trial,
    train,
)
from papers.memoir.intervention.schema import DreamerDecision, Intervention
from papers.memoir.intervention.telemetry import build_state


def pod(name="front-1", namespace="ns", *, request="500m", limit="1", init=None):
    return client.V1Pod(
        metadata=client.V1ObjectMeta(
            name=name,
            namespace=namespace,
            uid=f"uid-{namespace}-{name}",
            labels={"app": "frontend"},
        ),
        spec=client.V1PodSpec(
            containers=[
                client.V1Container(
                    name="app",
                    resources=client.V1ResourceRequirements(
                        requests={"cpu": request, "memory": "512Mi"}
                        if request is not None
                        else {},
                        limits={"cpu": limit, "memory": "1Gi"}
                        if limit is not None
                        else {},
                    ),
                )
            ],
            node_name="node-1",
            init_containers=init,
        ),
        status=client.V1PodStatus(phase="Running"),
    )


def kube_reader():
    members = [pod(), pod("front-2"), pod("other", "other-ns")]
    node = client.V1Node(
        metadata=client.V1ObjectMeta(name="node-1"),
        status=client.V1NodeStatus(allocatable={"cpu": "4", "memory": "8Gi"}),
    )
    dep = client.V1Deployment(
        metadata=client.V1ObjectMeta(
            name="frontend", namespace="ns", uid="deployment", generation=1
        ),
        spec=client.V1DeploymentSpec(
            replicas=2,
            selector=client.V1LabelSelector(match_labels={"app": "frontend"}),
            template=client.V1PodTemplateSpec(spec=members[0].spec),
        ),
        status=client.V1DeploymentStatus(
            observed_generation=1,
            ready_replicas=2,
            updated_replicas=2,
            available_replicas=2,
        ),
    )
    core = MagicMock(
        list_node=MagicMock(return_value=NS(items=[node])),
        list_pod_for_all_namespaces=MagicMock(return_value=NS(items=members)),
    )
    apps = MagicMock(list_namespaced_deployment=MagicMock(return_value=NS(items=[dep])))

    def metrics(*args, **kwargs):
        if args[2] == "nodes":
            return {
                "items": [
                    {
                        "metadata": {"name": "node-1"},
                        "usage": {"cpu": "1", "memory": "2Gi"},
                    }
                ]
            }
        return {
            "items": [
                {
                    "metadata": {
                        "name": p.metadata.name,
                        "namespace": p.metadata.namespace,
                    },
                    "containers": [{"usage": {"cpu": "250m", "memory": "200Mi"}}],
                }
                for p in members
            ]
        }

    custom = MagicMock(list_cluster_custom_object=MagicMock(side_effect=metrics))
    return KubernetesResources(core, custom, apps, "ns")


def snapshot(timestamp=100.0, replicas=2, p95=150.0, run="run-1"):
    dep = {
        "name": "frontend",
        "namespace": "ns",
        "uid": "dep-1",
        "generation": replicas,
        "observed_generation": replicas,
        "desired_replicas": replicas,
        "ready_replicas": replicas,
        "updated_replicas": replicas,
        "available_replicas": replicas,
        "template_resources": [{"requests": {"cpu": "500m"}}],
        "template_fingerprint": "template",
    }
    return {
        "observation_id": f"obs-{timestamp}-{run}",
        "observed_at": timestamp,
        "collection_run_id": run,
        "services": [
            {
                "name": "frontend",
                "replicas": replicas,
                "cpu_request_millicores": 500,
                "memory_request_mib": 512,
                "cpu_usage_millicores": 250,
                "memory_usage_mib": 200,
            }
        ],
        "deployments": [dep],
        "sla_threshold_ms": 200,
        "p95_latency_ms": p95,
        "endpoint_measurement": {
            "measurement_id": f"metric-{timestamp}-{run}",
            "endpoint_service": "frontend",
            "p95_latency_ms": p95,
            "sample_count": 120,
            "window_start": timestamp - 60,
            "window_end": timestamp,
            "source": "prometheus_endpoint_histogram",
            "metric": "http_request_duration_seconds",
            "selector": 'service="frontend"',
        },
    }


def acknowledgement(
    timestamp=101,
    *,
    action="scale_up",
    before=2,
    after=3,
    execution_id="exec-1",
    **kwargs,
):
    return ExecutionAcknowledgement(
        execution_id,
        f"decision-{execution_id}",
        "exp",
        timestamp,
        "frontend",
        action,
        before,
        after,
        kwargs.get("accepted", True),
        kwargs.get("dry_run", False),
        "memoir",
        "frontend",
        json.dumps({"deployment": "frontend", "replicas": after}),
        {"controller": "memoir"},
    )


def test_units_unset_requests_and_limits_are_separate():
    assert quantity("250m", 1000) == 250
    assert quantity("128Mi", 1 / 1024**2) == 128
    assert quantity(None) is None and quantity("garbage") is None
    result = container_allocation(pod(request=None, limit=None))
    assert result["cpu_request_millicores"] == 0  # known unset API request
    assert result["cpu_limit_millicores"] is None
    normal = container_allocation(pod(request="250m", limit="2"))
    assert (
        normal["cpu_request_millicores"] == 250
        and normal["cpu_limit_millicores"] == 2000
    )


def test_scheduler_init_max_and_native_sidecar_unknown():
    init = client.V1Container(
        name="init",
        resources=client.V1ResourceRequirements(requests={"cpu": "2", "memory": "1Gi"}),
    )
    assert container_allocation(pod(init=[init]))["cpu_request_millicores"] == 2000
    init.restart_policy = "Always"
    assert container_allocation(pod(init=[init]))["cpu_request_millicores"] is None


def test_real_capacity_uses_all_namespaces_and_preserves_identity():
    reader = kube_reader()
    data = reader.read()
    node = data["nodes"][0]
    assert node["allocatable_cpu_millicores"] == 4000
    assert node["cpu_headroom_millicores"] == 2500  # includes other namespace
    assert node["memory_headroom_mib"] == 8192 - 3 * 512
    assert node["cpu_usage_headroom_millicores"] == 3000
    service = data["services"][0]
    assert service["replicas"] == 2 and service["placement_counts"] == {"node-1": 2}
    assert service["cpu_limit_millicores"] == 1000
    assert service["cpu_usage_millicores"] == 250
    assert service["eligible_nodes"] == []
    assert data["deployments"][0]["uid"] == "deployment"
    assert data["deployments"][0]["template_fingerprint"]


def test_missing_metrics_do_not_become_zero():
    reader = kube_reader()
    reader.custom.list_cluster_custom_object.side_effect = RuntimeError("offline")
    data = reader.read()
    assert data["services"][0]["cpu_usage_millicores"] is None
    assert data["nodes"][0]["cpu_usage_headroom_millicores"] is None
    assert data["nodes"][0]["cpu_headroom_millicores"] == 2500
    assert len(data["resource_errors"]) == 2


@pytest.mark.asyncio
async def test_missing_histograms_do_not_substitute_probe_or_p50():
    reader = kube_reader()
    prom = MagicMock(query=AsyncMock(return_value=[]))
    data = await CompleteObservationCollector(
        reader, prom, endpoint_service="frontend", sla_threshold_ms=200
    ).collect()
    assert data["p95_latency_ms"] is None and data["endpoint_measurement"] is None
    assert data["services"][0]["cpu_throttled_ratio"] is None
    assert data["services"][0]["memory_pressure"] is None
    assert data["network_latency_samples"] == []


@pytest.mark.asyncio
async def test_endpoint_histogram_has_count_window_and_units():
    async def query(expression):
        if "histogram_quantile" in expression:
            return [{"metric": {}, "value": [1000, ".15"]}]
        if "increase(" in expression:
            return [{"metric": {}, "value": [1000, "120"]}]
        return []

    data = await CompleteObservationCollector(
        kube_reader(),
        MagicMock(query=AsyncMock(side_effect=query)),
        endpoint_service="frontend",
        sla_threshold_ms=200,
    ).collect()
    measurement = data["endpoint_measurement"]
    assert measurement["p95_latency_ms"] == 150
    assert measurement["window_start"] == 940 and measurement["window_end"] == 1000
    assert data["services"][0]["request_rate_rps"] == 2
    assert measurement["source"] == "prometheus_endpoint_histogram"


def test_outcome_waits_for_rollout_settle_and_disjoint_latency_window(tmp_path):
    recorder = VerifiedOutcomeRecorder(tmp_path)
    recorder.acknowledge(acknowledgement(), snapshot())
    recorder.observe(snapshot(102, 3, 120))
    assert recorder.eligible == 0
    recorder.observe(snapshot(150, 3, 120))  # window starts before settling ended
    assert recorder.eligible == 0
    recorder.observe(snapshot(180, 3, 120))
    assert recorder.eligible == 1 and not recorder.pending
    trial = json.loads(recorder.trials.path.read_text())
    assert trial["success"] is True and trial["eligible_for_training"] is True
    row, reason = sample_from_trial(trial)
    assert reason is None and row["kind"] == "replica_up" and row["y"] == 120


@pytest.mark.parametrize("changes", [{"accepted": False}, {"dry_run": True}])
def test_rejected_and_dry_run_actions_never_produce_training_labels(tmp_path, changes):
    recorder = VerifiedOutcomeRecorder(tmp_path)
    recorder.acknowledge(acknowledgement(**changes), snapshot())
    assert recorder.excluded == 1 and not recorder.pending
    trial = json.loads(recorder.trials.path.read_text())
    assert trial["success"] is None and not trial["eligible_for_training"]


@pytest.mark.parametrize("fault", ["uid", "resource", "readiness", "drift", "timeout"])
def test_unverified_or_confounded_outcomes_are_excluded(tmp_path, fault):
    recorder = VerifiedOutcomeRecorder(tmp_path)
    recorder.acknowledge(acknowledgement(), snapshot())
    recorder.observe(snapshot(102, 3, 120))
    after = snapshot(180, 3, 120)
    if fault == "uid":
        after["deployments"][0]["uid"] = "replacement"
    elif fault == "resource":
        after["deployments"][0]["template_fingerprint"] = "modified"
    elif fault == "readiness":
        after["deployments"][0]["ready_replicas"] = 1
    elif fault == "drift":
        after["endpoint_measurement"]["sample_count"] = 1000
    else:
        after = snapshot(500, 3, 120)
    recorder.observe(after)
    assert recorder.eligible == 0
    if fault == "readiness":
        assert recorder.pending
        recorder.close()
    assert recorder.excluded == 1


def test_a_new_patch_with_missing_telemetry_still_invalidates_previous_trial(tmp_path):
    recorder = VerifiedOutcomeRecorder(tmp_path)
    recorder.acknowledge(acknowledgement(), snapshot())
    recorder.acknowledge(
        acknowledgement(120, execution_id="exec-2", before=3, after=4), {}
    )
    assert not recorder.pending and recorder.excluded == 2
    assert "overlapping_verified_intervention" in recorder.trials.path.read_text()


def test_missing_endpoint_p95_is_retained_as_exclusion_not_success(tmp_path):
    recorder = VerifiedOutcomeRecorder(tmp_path)
    before = snapshot()
    before["endpoint_measurement"] = None
    recorder.acknowledge(acknowledgement(), before)
    trial = json.loads(recorder.trials.path.read_text())
    assert trial["success"] is None
    assert "measured_before_endpoint_p95_unavailable" in trial["exclusion_reasons"]


def test_empty_or_legacy_data_cannot_train_or_export_a_model(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "trials.jsonl").write_text(
        json.dumps({"p95_ms": 100, "action": "scale_up"}) + "\n"
    )
    report = train([source], tmp_path / "model")
    assert report["status"] == "insufficient_data" and not report["model_written"]
    assert report["eligible_trials"] == 0
    assert not (tmp_path / "model/replica_model.json").exists()


def valid_trial(timestamp, run, index):
    action = ("scale_down", "maintain", "scale_up")[index % 3]
    after_count = {"scale_down": 1, "maintain": 2, "scale_up": 3}[action]
    ack = acknowledgement(
        timestamp + 1, action=action, after=after_count, execution_id=f"{run}-{index}"
    )
    return {
        "schema_version": "memoir-replica-trial-v1",
        "study_design": "observational_baseline",
        "execution": asdict(ack),
        "before": snapshot(timestamp, run=run),
        "after": snapshot(timestamp + 80, after_count, 120, run),
        "eligible_for_training": True,
        "exclusion_reasons": [],
        "shadow_recommendation": False,
        "success": True,
        "verification": {
            "ready_since": timestamp + 2,
            "settle_seconds": 15,
            "measurement_id": f"metric-{timestamp + 80}-{run}",
        },
    }


def test_synthetic_test_fixture_exercises_training_and_restricted_predictions(tmp_path):
    source = tmp_path / "trials.jsonl"
    # Synthetic labels are used exclusively to test the trainer, never as live data.
    rows = [
        valid_trial(20000 * (group + 1) + i * 100, f"test-fixture-run-{group}", i)
        for group in range(3)
        for i in range(150)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = train([source], tmp_path / "model")
    assert report["status"] == "validated" and report["model_written"]
    model = ReplicaOutcomePredictor(tmp_path / "model/replica_model.json")
    before = snapshot(100)
    state = build_state(
        {"metadata": {"mop": before}},
        {},
        timestamp=101,
        experiment_id="test",
        dreamer=DreamerDecision("frontend", 2, 3),
    )
    prediction = model.predict(state, Intervention("replica_up", "frontend", 1))
    assert prediction.available and prediction.p95_latency_ms == 120
    assert not model.predict(
        state, Intervention("cpu_up", "frontend", 250, "request")
    ).available
    assert not model.predict(
        replace(state, observed_at=1), Intervention("replica_up", "frontend", 1)
    ).available
    outside = replace(
        state,
        services={
            "frontend": replace(state.services["frontend"], cpu_usage_millicores=99999)
        },
    )
    assert not model.predict(
        outside, Intervention("replica_up", "frontend", 1)
    ).available


def test_record_with_eligible_flag_but_without_proof_is_rejected():
    row = valid_trial(100, "r", 2)
    row["execution"]["kubernetes_response"] = "missing"
    assert sample_from_trial(row)[0] is None
    row = valid_trial(100, "r", 2)
    row["shadow_recommendation"] = True
    assert sample_from_trial(row)[0] is None


def test_unvalidated_model_is_rejected(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "memoir-replica-predictor-v1",
                "validation": {"passed": False},
            }
        )
    )
    with pytest.raises(ValueError):
        ReplicaOutcomePredictor(path)


def test_collection_runner_uses_background_snapshot_without_actuator(tmp_path):
    class Collector:
        async def collect(self):
            value = snapshot(time.time())
            value["services"][0]["replicas"] = 2
            return value

    runner = OutcomeCollectionRunner(
        tmp_path, lambda: Collector(), interval_seconds=0.05
    )
    try:
        deadline = time.monotonic() + 2
        while not runner.latest and time.monotonic() < deadline:
            time.sleep(0.01)
        observed = runner.latest
        assert observed["services"][0]["replicas"] == 2
        observed["services"][0]["replicas"] = 99
        assert runner.latest["services"][0]["replicas"] == 2
        assert runner.observed >= 1 and runner.errors == 0
    finally:
        runner.close()


def test_raw_request_p95_requires_complete_window_and_real_samples():
    from traffic.measurements import RequestMeasurements

    samples = RequestMeasurements()
    assert samples.measurement("online-boutique", "frontend", timestamp=100) is None
    samples.enable(timestamp=0)
    for i in range(20):
        samples.record("online-boutique", 10 + i, i != 0, timestamp=80 + i)
    assert samples.measurement("online-boutique", "frontend", timestamp=30) is None
    measured = samples.measurement("online-boutique", "frontend", timestamp=100)
    assert measured["sample_count"] == 20
    assert measured["p95_latency_ms"] is None
    assert measured["attempt_duration_p95_ms"] == pytest.approx(28.05)
    assert measured["failed_requests"] == 1
    assert measured["source"] == "traffic_generator_requests"
    assert samples.measurement("teastore", "frontend", timestamp=100) is None
    samples.disable()
    assert samples.measurement("online-boutique", "frontend", timestamp=100) is None


def test_mixed_or_dropped_request_windows_are_not_used():
    from traffic.measurements import RequestMeasurements

    samples = RequestMeasurements(capacity=20)
    samples.enable(timestamp=0)
    for i in range(21):
        samples.record("online-boutique", 10, True, timestamp=80 + i)
    assert samples.measurement("online-boutique", "frontend", timestamp=101) is None
    samples = RequestMeasurements()
    samples.enable(timestamp=0)
    for i in range(20):
        samples.record(
            "online-boutique", 10, True, timestamp=80 + i, stream_id=str(i % 2)
        )
    assert samples.measurement("online-boutique", "frontend", timestamp=100) is None


@pytest.mark.asyncio
async def test_raw_capture_preserves_existing_traffic_consume_buffer(monkeypatch):
    from traffic.generator import RealTrafficGenerator
    from traffic.measurements import RequestMeasurements

    samples = RequestMeasurements()
    samples.enable(timestamp=0)
    monkeypatch.setattr("traffic.generator.REQUEST_MEASUREMENTS", samples)
    generator = RealTrafficGenerator()
    for i in range(20):
        await generator._record_request("online-boutique", True, latency_ms=10 + i)
    assert generator._requests_total == 20
    assert len(generator.consume_latency_samples()) == 20
    assert generator.consume_latency_samples() == []
    assert len(samples._samples) == 20


@pytest.mark.asyncio
async def test_raw_endpoint_measurement_fills_missing_histogram_without_substitution():
    measurement = snapshot()["endpoint_measurement"]
    measurement.update(
        source="traffic_generator_requests",
        metric="raw_http_request_duration_ms",
        selector="traffic_service=online-boutique",
        failed_requests=0,
    )
    data = await CompleteObservationCollector(
        kube_reader(),
        MagicMock(query=AsyncMock(return_value=[])),
        endpoint_service="frontend",
        sla_threshold_ms=200,
        raw_endpoint_provider=lambda: measurement,
    ).collect()
    assert data["endpoint_measurement"]["source"] == "traffic_generator_requests"
    assert data["p95_latency_ms"] == 150


def test_request_failure_outcome_is_retained_but_not_a_latency_training_label(tmp_path):
    recorder = VerifiedOutcomeRecorder(tmp_path)
    before = snapshot()
    before["endpoint_measurement"].update(
        source="traffic_generator_requests",
        failed_requests=0,
        metric="raw_http_request_duration_ms",
        selector="traffic_service=online-boutique",
    )
    recorder.acknowledge(acknowledgement(), before)
    recorder.observe(snapshot(102, 3))
    after = snapshot(180, 3)
    after["p95_latency_ms"] = None
    after["endpoint_measurement"].update(
        source="traffic_generator_requests",
        p95_latency_ms=None,
        attempt_duration_p95_ms=10,
        failed_requests=10,
        metric="raw_http_request_duration_ms",
        selector="traffic_service=online-boutique",
    )
    recorder.observe(after)
    assert recorder.eligible == 0 and recorder.excluded == 1
    record = json.loads(recorder.trials.path.read_text())
    assert record["success"] is False
    assert record["measured_outcome_kind"] == "request_failure_window"
    assert sample_from_trial(record)[0] is None


def test_failed_attempt_timings_cannot_be_imported_as_endpoint_p95():
    record = valid_trial(100, "r", 2)
    record["before"]["endpoint_measurement"].update(
        source="traffic_generator_requests", failed_requests=20
    )
    assert sample_from_trial(record)[0] is None


def test_read_only_control_blocks_executor_write_even_when_replicas_race():
    from experiments.mop_baseline_control import ReadOnlyAppsClient
    from controllers.executor import KubernetesScalingExecutor
    from controllers.types import ControllerAction

    dep = NS(
        metadata=NS(name="frontend", labels={"app": "frontend"}), spec=NS(replicas=3)
    )
    apps = MagicMock(list_namespaced_deployment=MagicMock(return_value=NS(items=[dep])))
    result = KubernetesScalingExecutor(ReadOnlyAppsClient(apps)).apply(
        "ns", ControllerAction("maintain", "frontend"), 2, "control"
    )
    assert not result.accepted
    apps.patch_namespaced_deployment.assert_not_called()


@pytest.mark.asyncio
async def test_manager_binds_acknowledgement_to_actual_executor_result(
    tmp_path, monkeypatch
):
    from controllers.manager import ControllerManager
    from controllers.types import ControllerAction, ExecutionResult
    from storage.controller_io import ControllerStorage

    monkeypatch.setenv("CEB_MEMOIR_MOP_ENABLED", "true")
    before = snapshot(time.time())
    executor = MagicMock(
        get_replicas=MagicMock(return_value=2),
        apply=MagicMock(
            return_value=ExecutionResult(True, "frontend", 2, 2, k8s_response="no-op")
        ),
    )
    encoder = MagicMock()
    encoder.build_graph.return_value.to_dict.return_value = {}
    manager = ControllerManager(
        storage=ControllerStorage(tmp_path),
        executor=executor,
        observation_encoder=encoder,
    )
    manager.selected_id, manager.mode = "memoir", "active"
    manager.configs["memoir"].update(
        mop_collect_outcomes=True,
        mop_sla_threshold_ms=200,
        target_services=["frontend"],
        target_namespace="ns",
    )
    manager._mop_outcome_collector = MagicMock(latest=before)
    manager._plugin = MagicMock(
        act=MagicMock(
            return_value=ControllerAction(
                "maintain", "frontend", metadata={"controller": "memoir"}
            )
        )
    )
    manager._collector.collect_all = AsyncMock(return_value={})
    manager.safety.record_applied = MagicMock()
    manager.workload_inspector.get_workload_snapshot = AsyncMock(
        return_value={
            "source": "kubernetes",
            "metrics_source": "none",
            "namespace": "ns",
            "services": [{"service": "frontend", "running_pods": 2}],
        }
    )
    await manager._tick()
    manager.safety.record_applied.assert_not_called()
    manager._mop_outcome_collector.acknowledge.assert_called_once()
    ack, observed = manager._mop_outcome_collector.acknowledge.call_args.args
    assert ack.controller == "memoir" and ack.accepted and not ack.dry_run
    assert ack.replicas_before == ack.replicas_after == 2
    assert ack.execution_id != ack.decision_id
    assert observed["observation_id"] == before["observation_id"]
    recorder = manager._mop_outcome_collector
    await manager.stop()
    recorder.close.assert_called_once()
    assert manager._mop_outcome_collector is None
