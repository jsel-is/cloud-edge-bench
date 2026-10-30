"""Isolated KWOK cluster helpers for controller scalability tests.

KWOK fakes kubelets, so nodes and pods exist in the API server without
physical compute. This is a control-plane scale test, not a QoS or
resource-contention experiment.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


DEFAULT_CLUSTER = "ceb-kwok"
DEFAULT_NAMESPACE = "ceb-kwok"
KWOK_NODE_LABEL = "type"
KWOK_NODE_VALUE = "kwok"


def kwokctl_bin() -> str:
    override = os.environ.get("CEB_KWOKCTL")
    if override:
        return override
    local = Path(__file__).resolve().parents[1] / ".tools" / "kwokctl"
    if local.exists() and os.access(local, os.X_OK):
        return str(local)
    found = shutil.which("kwokctl")
    if not found:
        raise FileNotFoundError(
            "kwokctl is not installed. Run scripts/run_kwok_scalability.sh "
            "or set CEB_KWOKCTL."
        )
    return found


def fake_node_manifest(index: int) -> dict[str, Any]:
    name = f"kwok-node-{index}"
    return {
        "apiVersion": "v1",
        "kind": "Node",
        "metadata": {
            "name": name,
            "labels": {
                KWOK_NODE_LABEL: KWOK_NODE_VALUE,
                "kubernetes.io/hostname": name,
                "kubernetes.io/role": "agent",
            },
            "annotations": {
                "node.alpha.kubernetes.io/ttl": "0",
                "kwok.x-k8s.io/node": "fake",
            },
        },
        "spec": {
            "taints": [
                {
                    "key": "kwok.x-k8s.io/node",
                    "value": "fake",
                    "effect": "NoSchedule",
                }
            ]
        },
        "status": {
            "capacity": {
                "cpu": "32",
                "memory": "256Gi",
                "pods": "110",
            },
            "allocatable": {
                "cpu": "32",
                "memory": "256Gi",
                "pods": "110",
            },
        },
    }


def fake_deployment_manifest(service: str, namespace: str, replicas: int = 1) -> dict[str, Any]:
    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": service,
            "namespace": namespace,
            "labels": {"app": service, "ceb-kwok": "1"},
        },
        "spec": {
            "replicas": replicas,
            "selector": {"matchLabels": {"app": service}},
            "template": {
                "metadata": {
                    "labels": {"app": service, "ceb-kwok": "1"},
                    "annotations": {"kwok.x-k8s.io/node": "fake"},
                },
                "spec": {
                    "nodeSelector": {KWOK_NODE_LABEL: KWOK_NODE_VALUE},
                    "tolerations": [
                        {
                            "key": "kwok.x-k8s.io/node",
                            "operator": "Exists",
                            "effect": "NoSchedule",
                        }
                    ],
                    "containers": [
                        {
                            "name": "fake",
                            "image": "fake.registry/kwok:none",
                            "resources": {
                                "requests": {"cpu": "1m", "memory": "8Mi"},
                            },
                        }
                    ],
                },
            },
        },
    }


def required_node_count(service_count: int, max_replicas: int = 10) -> int:
    """Enough fake nodes for worst-case replica occupancy."""
    pods = max(1, service_count * max_replicas)
    return max(6, (pods + 109) // 110)


class KwokCluster:
    """Create, stage, and tear down an isolated kwokctl cluster."""

    def __init__(
        self,
        name: str = DEFAULT_CLUSTER,
        namespace: str = DEFAULT_NAMESPACE,
        kwokctl: str | None = None,
    ) -> None:
        self.name = name
        self.namespace = namespace
        self.kwokctl = kwokctl or kwokctl_bin()

    def context(self) -> str:
        return f"kwok-{self.name}"

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.kwokctl, "--name", self.name, *args],
            check=check,
            text=True,
            capture_output=True,
        )

    def exists(self) -> bool:
        result = self._run("get", "clusters", check=False)
        names = {line.strip() for line in result.stdout.splitlines() if line.strip()}
        return self.name in names

    def create(self, wait_seconds: int = 90) -> None:
        if self.exists():
            return
        result = self._run("create", "cluster", "--wait", f"{wait_seconds}s", check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout)

    def delete(self) -> None:
        if self.exists():
            self._run("delete", "cluster", "--name", self.name, check=False)

    def kubectl(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return self._run("kubectl", *args, check=check)

    def ensure_namespace(self) -> None:
        result = self.kubectl("create", "namespace", self.namespace, check=False)
        if result.returncode != 0 and "AlreadyExists" not in (result.stderr + result.stdout):
            raise RuntimeError(result.stderr or result.stdout)

    def apply_objects(self, objects: list[dict[str, Any]]) -> None:
        import yaml

        payload = "".join(
            yaml.safe_dump(item, sort_keys=False) + "---\n" for item in objects
        )
        applied = subprocess.run(
            [
                self.kwokctl,
                "--name",
                self.name,
                "kubectl",
                "apply",
                "-f",
                "-",
            ],
            check=False,
            text=True,
            input=payload,
            capture_output=True,
        )
        if applied.returncode != 0:
            raise RuntimeError(applied.stderr or applied.stdout)

    def stage(self, service_count: int, *, max_replicas: int = 10) -> list[str]:
        """Replace staged services so exactly ``service_count`` deployments exist."""
        self.ensure_namespace()
        self.kubectl(
            "delete",
            "deploy",
            "-n",
            self.namespace,
            "-l",
            "ceb-kwok=1",
            "--wait=true",
            check=False,
        )
        nodes = required_node_count(service_count, max_replicas)
        services = [f"service-{index}" for index in range(service_count)]
        objects = [fake_node_manifest(index) for index in range(nodes)]
        objects.extend(
            fake_deployment_manifest(service, self.namespace) for service in services
        )
        self.apply_objects(objects)
        deadline = time.time() + 60
        while time.time() < deadline:
            result = self.kubectl(
                "get",
                "deploy",
                "-n",
                self.namespace,
                "-l",
                "ceb-kwok=1",
                "-o",
                "json",
                check=False,
            )
            try:
                payload = json.loads(result.stdout or "{}")
            except json.JSONDecodeError:
                payload = {}
            items = payload.get("items") or []
            ready = [
                item
                for item in items
                if int((item.get("status") or {}).get("readyReplicas") or 0) >= 1
            ]
            if len(ready) >= service_count:
                return services
            time.sleep(1)
        raise TimeoutError(
            f"KWOK deployments did not become ready for N={service_count}: {result.stderr or result.stdout}"
        )
