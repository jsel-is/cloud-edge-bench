"""Scope and race guards for the opt-in live experiment runner."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock
import json

import pytest

from experiments.mop_live_suite import ScopedReplicaClient, workload_snapshot


def deployment(count=1, uid="owned", version="v1"):
    return NS(
        metadata=NS(name="frontend", uid=uid, resource_version=version),
        spec=NS(
            replicas=count, template=NS(to_dict=lambda: {"resources": "unchanged"})
        ),
    )


def test_scope_allows_only_one_replica_with_compare_and_swap():
    initial = deployment()
    apps = MagicMock(
        read_namespaced_deployment=MagicMock(return_value=initial),
        patch_namespaced_deployment=MagicMock(return_value=deployment(2, version="v2")),
    )
    events = MagicMock()
    scope = ScopedReplicaClient(apps, "ns", initial, events)
    scope.patch_namespaced_deployment(
        name="frontend", namespace="ns", body={"spec": {"replicas": 2}}
    )
    assert apps.patch_namespaced_deployment.call_args.kwargs["body"] == {
        "metadata": {"resourceVersion": "v1"},
        "spec": {"replicas": 2},
    }
    assert scope.last_count == 2
    events.write.assert_called_once()


@pytest.mark.parametrize(
    "name,namespace,body",
    [
        ("cartservice", "ns", {"spec": {"replicas": 2}}),
        ("frontend", "wrong", {"spec": {"replicas": 2}}),
        ("frontend", "ns", {"spec": {"replicas": 4}}),
        ("frontend", "ns", {"spec": {"replicas": 2, "template": {}}}),
        ("frontend", "ns", {"spec": {"replicas": True}}),
    ],
)
def test_scope_rejects_other_services_resources_and_bounds(name, namespace, body):
    apps = MagicMock()
    scope = ScopedReplicaClient(apps, "ns", deployment(), MagicMock())
    with pytest.raises(ValueError):
        scope.patch_namespaced_deployment(name=name, namespace=namespace, body=body)
    apps.patch_namespaced_deployment.assert_not_called()


def test_scope_rejects_replacement_deployment_and_racing_noop():
    for changed in (deployment(uid="replacement"), deployment(2)):
        apps = MagicMock(read_namespaced_deployment=MagicMock(return_value=changed))
        scope = ScopedReplicaClient(apps, "ns", deployment(), MagicMock())
        with pytest.raises(ValueError):
            scope.patch_namespaced_deployment(
                name="frontend", namespace="ns", body={"spec": {"replicas": 2}}
            )
        apps.patch_namespaced_deployment.assert_not_called()


def test_legacy_workload_adapter_uses_percentages_separate_from_physical_capacity():
    result = workload_snapshot(
        {
            "services": [
                {
                    "name": "frontend",
                    "replicas": 2,
                    "cpu_limit_millicores": 1000,
                    "cpu_usage_millicores": 250,
                    "memory_limit_mib": 1024,
                    "memory_usage_mib": 512,
                }
            ],
            "nodes": [{"name": "physical"}],
        },
        "ns",
    )
    assert result["services"][0]["avg_cpu_utilization_pct"] == 25
    assert result["services"][0]["avg_memory_utilization_pct"] == 50
    assert result["cluster_nodes"] == [{"name": "physical"}]


def test_analysis_uses_recorded_sla_and_distinguishes_window_quantiles(tmp_path):
    from experiments.analyze_mop_live_suite import summarize

    case = tmp_path / "steady"
    (case / "verified").mkdir(parents=True)
    (case / "case.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "traffic": {"requests_total": 100, "requests_failed": 0},
            }
        )
    )
    observations = [
        {
            "observed_at": i,
            "p95_latency_ms": value,
            "sla_threshold_ms": 100,
            "deployments": [{"name": "frontend", "desired_replicas": i + 1}],
        }
        for i, value in enumerate((90, 150))
    ]
    (case / "verified/observations.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in observations)
    )
    result = summarize(tmp_path)[0]
    assert result["median_window_p95_ms"] == 120
    assert result["sla_violating_window_fraction"] == 0.5
    assert result["sla_threshold_ms"] == 100
    assert result["min_frontend_replicas"] == 1 and result["max_frontend_replicas"] == 2


def test_analysis_separates_api_judgments_from_predictor_recommendations(tmp_path):
    from experiments.analyze_mop_live_suite import summarize

    case = tmp_path / "steady"
    (case / "agent_data/mop").mkdir(parents=True)
    (case / "case.json").write_text(json.dumps({"status": "completed"}))
    decisions = [
        {
            "arbitration": {"status": "no_recommendation"},
            "selection": {
                "status": "shadow_recommended",
                "request_attempted": True,
                "api_elapsed_ms": 25,
            },
        },
        {
            "arbitration": {"status": "no_recommendation"},
            "selection": {
                "status": "no_recommendation",
                "request_attempted": False,
                "reason": "request_interval_not_elapsed",
                "api_elapsed_ms": None,
            },
        },
    ]
    (case / "agent_data/mop/decisions.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in decisions)
    )
    result = summarize(tmp_path)[0]
    assert result["shadow_recommendations"] == 0
    assert result["decisions_shadow_recommendations"] == 1
    assert result["decisions_api_requests"] == 1
    assert result["median_decisions_api_ms"] == 25
    assert result["decisions_abstention_reasons"] == {"request_interval_not_elapsed": 1}
    assert result["qualified_trials"] == 0
