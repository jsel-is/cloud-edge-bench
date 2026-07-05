"""Apply validated scaling actions via the Kubernetes API."""

from __future__ import annotations

import json
import time
from typing import Any

from common.logging import get_logger
from controllers.types import ControllerAction, ExecutionResult

logger = get_logger(__name__)


class KubernetesScalingExecutor:
    """Patch Deployment replica counts in a target namespace."""

    def __init__(self, k8s_apps: Any | None = None) -> None:
        self._apps = k8s_apps

    def _client(self) -> Any:
        if self._apps is None:
            from kubernetes import client, config as k8s_config

            try:
                k8s_config.load_incluster_config()
            except Exception:  # noqa: BLE001
                k8s_config.load_kube_config()
            self._apps = client.AppsV1Api()
        return self._apps

    def get_replicas(self, namespace: str, service: str) -> int:
        try:
            dep = self._find_deployment(namespace, service)
            if dep is None:
                return 0
            return int(dep.spec.replicas or 0)
        except Exception:  # noqa: BLE001
            return 0

    def apply(
        self,
        namespace: str,
        action: ControllerAction,
        new_replicas: int,
        controller_name: str,
        dry_run: bool = False,
    ) -> ExecutionResult:
        old = self.get_replicas(namespace, action.target_service)
        if dry_run:
            logger.info(
                "scaling_dry_run",
                controller=controller_name,
                service=action.target_service,
                old=old,
                new=new_replicas,
                action=action.action,
            )
            return ExecutionResult(
                accepted=True,
                service=action.target_service,
                old_replicas=old,
                new_replicas=new_replicas,
                reason="dry-run",
                k8s_response="skipped",
                dry_run=True,
            )

        if new_replicas == old and action.action == "maintain":
            return ExecutionResult(
                accepted=True,
                service=action.target_service,
                old_replicas=old,
                new_replicas=old,
                reason="maintain",
                k8s_response="no-op",
            )

        try:
            dep = self._find_deployment(namespace, action.target_service)
            if dep is None:
                return ExecutionResult(
                    accepted=False,
                    service=action.target_service,
                    old_replicas=old,
                    new_replicas=new_replicas,
                    reason=f"Deployment not found for {action.target_service}",
                    k8s_response="not_found",
                )
            dep_name = dep.metadata.name
            body = {"spec": {"replicas": new_replicas}}
            api = self._client()
            resp = api.patch_namespaced_deployment(
                name=dep_name,
                namespace=namespace,
                body=body,
            )
            k8s_msg = json.dumps({"deployment": dep_name, "replicas": resp.spec.replicas})
            logger.info(
                "scaling_applied",
                controller=controller_name,
                service=action.target_service,
                old=old,
                new=new_replicas,
                deployment=dep_name,
            )
            return ExecutionResult(
                accepted=True,
                service=action.target_service,
                old_replicas=old,
                new_replicas=new_replicas,
                k8s_response=k8s_msg,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("scaling_failed", service=action.target_service, error=str(exc))
            return ExecutionResult(
                accepted=False,
                service=action.target_service,
                old_replicas=old,
                new_replicas=new_replicas,
                reason=str(exc),
                k8s_response="error",
            )

    def _find_deployment(self, namespace: str, service: str) -> Any | None:
        api = self._client()
        deps = api.list_namespaced_deployment(namespace=namespace)
        for dep in deps.items:
            labels = dep.metadata.labels or {}
            if labels.get("app") == service or dep.metadata.name == service:
                return dep
            if service in (dep.metadata.name or ""):
                return dep
        return None
