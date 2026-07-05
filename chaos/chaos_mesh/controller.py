"""Chaos engineering integration via Chaos Mesh."""

from __future__ import annotations

import asyncio
from typing import Any

import yaml

from telemetry.schemas.config import ChaosAction, ExperimentScenario
from common.logging import get_logger

logger = get_logger(__name__)


class ChaosController:
    """Schedule and execute chaos experiments using Chaos Mesh CRDs."""

    CHAOS_API = "chaos-mesh.org/v1alpha1"

    def __init__(self, namespace: str = "cloud-edge-bench") -> None:
        self.namespace = namespace
        self._k8s_client = None

    def _get_k8s_client(self):
        if self._k8s_client is None:
            try:
                from kubernetes import client, config

                try:
                    config.load_incluster_config()
                except config.ConfigException:
                    config.load_kube_config()
                self._k8s_client = client.CustomObjectsApi()
            except Exception as exc:
                logger.warning("chaos_k8s_unavailable", error=str(exc))
        return self._k8s_client

    async def execute_scenario(self, scenario: ExperimentScenario) -> list[str]:
        """Execute all chaos actions for a scenario."""
        applied: list[str] = []
        for action in scenario.chaos:
            name = await self._apply_action(action)
            if name:
                applied.append(name)
        return applied

    async def _apply_action(self, action: ChaosAction) -> str | None:
        """Apply a single chaos action."""
        await asyncio.sleep(action.start_after)

        kind_map = {
            "pod_failure": ("PodChaos", self._pod_failure_spec),
            "node_failure": ("PodChaos", self._node_failure_spec),
            "network_delay": ("NetworkChaos", self._network_delay_spec),
            "cpu_stress": ("StressChaos", self._cpu_stress_spec),
            "memory_stress": ("StressChaos", self._memory_stress_spec),
            "disk_stress": ("IOChaos", self._disk_stress_spec),
        }

        if action.type not in kind_map:
            logger.warning("unknown_chaos_type", type=action.type)
            return None

        kind, spec_fn = kind_map[action.type]
        name = f"ceb-{action.type}-{int(asyncio.get_event_loop().time())}"
        body = {
            "apiVersion": self.CHAOS_API,
            "kind": kind,
            "metadata": {"name": name, "namespace": self.namespace},
            "spec": spec_fn(action),
        }

        api = self._get_k8s_client()
        if api:
            try:
                api.create_namespaced_custom_object(
                    group="chaos-mesh.org",
                    version="v1alpha1",
                    namespace=self.namespace,
                    plural=self._plural_for_kind(kind),
                    body=body,
                )
                logger.info("chaos_applied", name=name, type=action.type)
            except Exception as exc:
                logger.warning("chaos_apply_failed", error=str(exc))
                return None
        else:
            logger.info("chaos_simulated", name=name, type=action.type, spec=body["spec"])

        await asyncio.sleep(action.duration)
        await self._cleanup(name, kind)
        return name

    async def _cleanup(self, name: str, kind: str) -> None:
        """Remove chaos experiment after duration."""
        api = self._get_k8s_client()
        if api:
            try:
                api.delete_namespaced_custom_object(
                    group="chaos-mesh.org",
                    version="v1alpha1",
                    namespace=self.namespace,
                    plural=self._plural_for_kind(kind),
                    name=name,
                )
            except Exception:
                pass

    @staticmethod
    def _plural_for_kind(kind: str) -> str:
        return {
            "PodChaos": "podchaos",
            "NetworkChaos": "networkchaos",
            "StressChaos": "stresschaos",
            "IOChaos": "iochaos",
        }.get(kind, "podchaos")

    def _pod_failure_spec(self, action: ChaosAction) -> dict[str, Any]:
        return {
            "action": "pod-kill",
            "mode": "one",
            "duration": f"{action.duration}s",
            "selector": {
                "namespaces": [self.namespace],
                "labelSelectors": {"app": action.target},
            },
        }

    def _node_failure_spec(self, action: ChaosAction) -> dict[str, Any]:
        return {
            "action": "pod-kill",
            "mode": "all",
            "duration": f"{action.duration}s",
            "selector": {
                "namespaces": [self.namespace],
                "nodeSelectors": {"kubernetes.io/hostname": action.target},
            },
        }

    def _network_delay_spec(self, action: ChaosAction) -> dict[str, Any]:
        delay = action.latency_ms or 200
        jitter = action.jitter_ms or 50
        loss = action.loss_pct or 0.0
        selector: dict[str, Any] = {"namespaces": [self.namespace]}
        if action.target not in ("all", ""):
            selector["labelSelectors"] = {"tier": action.target}
        return {
            "action": "delay",
            "mode": "all",
            "duration": f"{action.duration}s",
            "delay": {"latency": f"{delay}ms", "jitter": f"{jitter}ms"},
            "loss": {"loss": f"{loss}%", "correlation": "25"},
            "selector": selector,
        }

    def _cpu_stress_spec(self, action: ChaosAction) -> dict[str, Any]:
        workers = max(1, int((action.intensity or 50) / 10))
        selector: dict[str, Any] = {"namespaces": [self.namespace]}
        if action.target not in ("all", ""):
            selector["labelSelectors"] = {"node-role": action.target}
        return {
            "mode": "one",
            "duration": f"{action.duration}s",
            "stressors": {"cpu": {"workers": workers, "load": int(action.intensity or 50)}},
            "selector": selector,
        }

    def _memory_stress_spec(self, action: ChaosAction) -> dict[str, Any]:
        size = f"{int(action.intensity or 50)}%"
        selector: dict[str, Any] = {"namespaces": [self.namespace]}
        if action.target not in ("all", ""):
            selector["labelSelectors"] = {"node-role": action.target}
        return {
            "mode": "one",
            "duration": f"{action.duration}s",
            "stressors": {"memory": {"workers": 1, "size": size}},
            "selector": selector,
        }

    def _disk_stress_spec(self, action: ChaosAction) -> dict[str, Any]:
        return {
            "action": "latency",
            "mode": "one",
            "duration": f"{action.duration}s",
            "delay": f"{int(action.intensity or 100)}ms",
            "selector": {"namespaces": [self.namespace]},
        }

    def generate_manifests(self, scenario: ExperimentScenario) -> str:
        """Generate Chaos Mesh YAML manifests for a scenario."""
        manifests = []
        for i, action in enumerate(scenario.chaos):
            kind_map = {
                "pod_failure": "PodChaos",
                "node_failure": "PodChaos",
                "network_delay": "NetworkChaos",
                "cpu_stress": "StressChaos",
                "memory_stress": "StressChaos",
            }
            kind = kind_map.get(action.type, "PodChaos")
            spec_fn = getattr(self, f"_{action.type}_spec", self._pod_failure_spec)
            manifest = {
                "apiVersion": self.CHAOS_API,
                "kind": kind,
                "metadata": {"name": f"ceb-{scenario.name.lower().replace(' ', '-')}-{i}"},
                "spec": spec_fn(action),
            }
            manifests.append(manifest)
        return yaml.dump_all(manifests, default_flow_style=False)
