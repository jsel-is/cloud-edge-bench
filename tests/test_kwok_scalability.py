from __future__ import annotations

from types import SimpleNamespace

from controllers.executor import KubernetesScalingExecutor
from controllers.types import ControllerAction
from experiments.kwok_cluster import (
    fake_deployment_manifest,
    fake_node_manifest,
    required_node_count,
)
from experiments.kwok_controller_scalability import run_controller_interval, summarize
import pandas as pd


class _FakeApps:
    def __init__(self, names: list[str]) -> None:
        self.items = [
            SimpleNamespace(
                metadata=SimpleNamespace(name=name, labels={"app": name}),
                spec=SimpleNamespace(replicas=1),
            )
            for name in names
        ]
        self.list_calls = 0
        self.patch_calls = 0

    def list_namespaced_deployment(self, namespace: str) -> SimpleNamespace:
        del namespace
        self.list_calls += 1
        return SimpleNamespace(items=self.items)

    def patch_namespaced_deployment(
        self, name: str, namespace: str, body: dict
    ) -> SimpleNamespace:
        del namespace
        self.patch_calls += 1
        for item in self.items:
            if item.metadata.name == name:
                item.spec.replicas = body["spec"]["replicas"]
                return item
        raise KeyError(name)


def test_kwok_manifests_are_fake() -> None:
    node = fake_node_manifest(3)
    deploy = fake_deployment_manifest("service-3", "ceb-kwok", replicas=2)
    assert node["metadata"]["annotations"]["kwok.x-k8s.io/node"] == "fake"
    assert node["metadata"]["labels"]["type"] == "kwok"
    assert deploy["spec"]["replicas"] == 2
    assert deploy["spec"]["template"]["spec"]["nodeSelector"]["type"] == "kwok"
    assert required_node_count(10) >= 6
    assert required_node_count(200) >= 19


def test_kwok_interval_uses_executor_for_every_service() -> None:
    names = [f"service-{index}" for index in range(5)]
    apps = _FakeApps(names)
    executor = KubernetesScalingExecutor(k8s_apps=apps)
    rows = [
        {
            "name": name,
            "cpu_pct": 90.0,
            "memory_pct": 40.0,
            "running_pods": 1,
            "pod_count": 1,
        }
        for name in names
    ]

    def decide(service: str, row: dict) -> ControllerAction:
        del row
        return ControllerAction(action="maintain", target_service=service)

    stats = run_controller_interval(
        controller_id="hpa",
        decide=decide,
        executor=executor,
        namespace="ceb-kwok",
        rows=rows,
    )
    assert stats["accepted"] == 5
    assert apps.list_calls >= 5
    assert apps.patch_calls == 0


def test_kwok_summary_reports_per_service_cost() -> None:
    raw = pd.DataFrame(
        [
            {
                "controller": "hpa",
                "managed_services": 10,
                "interval_ms": 20.0,
                "per_service_ms": 2.0,
                "accepted_actions": 10,
                "scaled_actions": 1,
            },
            {
                "controller": "hpa",
                "managed_services": 10,
                "interval_ms": 30.0,
                "per_service_ms": 3.0,
                "accepted_actions": 10,
                "scaled_actions": 1,
            },
        ]
    )
    summary = summarize(raw)
    assert list(summary["managed_services"]) == [10]
    assert abs(float(summary.iloc[0]["interval_ms_mean"]) - 25.0) < 1e-6
    assert abs(float(summary.iloc[0]["per_service_ms_mean"]) - 2.5) < 1e-6
