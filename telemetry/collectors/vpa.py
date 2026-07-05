"""Vertical Pod Autoscaler recommendation integration."""

from __future__ import annotations

from typing import Any

from telemetry.schemas.config import get_settings
from common.logging import get_logger

logger = get_logger(__name__)


class VPARecommender:
    """Fetch and parse VPA recommendations from Kubernetes."""

    def __init__(self, namespace: str = "cloud-edge-bench", enabled: bool | None = None) -> None:
        self.namespace = namespace
        self.enabled = enabled if enabled is not None else get_settings().vpa_enabled
        self._k8s_client = None

    def _get_k8s_client(self):
        """Lazy-load Kubernetes client."""
        if self._k8s_client is None:
            try:
                from kubernetes import client, config

                try:
                    config.load_incluster_config()
                except config.ConfigException:
                    config.load_kube_config()
                self._k8s_client = client.CustomObjectsApi()
            except Exception as exc:
                logger.debug("k8s_client_unavailable", error=str(exc))
        return self._k8s_client

    async def get_recommendations(self) -> list[dict[str, Any]]:
        """Fetch VPA recommendations for all targets in namespace."""
        if not self.enabled:
            return self._fallback_recommendations()

        api = self._get_k8s_client()
        if api is None:
            return self._fallback_recommendations()

        recommendations: list[dict[str, Any]] = []
        try:
            result = api.list_namespaced_custom_object(
                group="autoscaling.k8s.io",
                version="v1",
                namespace=self.namespace,
                plural="verticalpodautoscalers",
            )
            for item in result.get("items", []):
                target = item.get("spec", {}).get("targetRef", {})
                target_name = target.get("name", "unknown")
                status = item.get("status", {})
                for container_rec in status.get("recommendation", {}).get("containerRecommendations", []):
                    container = container_rec.get("containerName", target_name)
                    target_rec = container_rec.get("target", {})
                    rec = {"target": target_name, "container": container}
                    if "cpu" in target_rec:
                        rec["cpu"] = self._parse_quantity(target_rec["cpu"])
                    if "memory" in target_rec:
                        rec["memory"] = self._parse_quantity(target_rec["memory"])
                    recommendations.append(rec)
        except Exception as exc:
            err = str(exc)
            if "404" in err or "Not Found" in err:
                logger.debug("vpa_not_installed", error=err)
            else:
                logger.warning("vpa_fetch_error", error=err)
            return self._fallback_recommendations()

        if recommendations:
            logger.info("vpa_recommendations_fetched", count=len(recommendations))
        return recommendations or self._fallback_recommendations()

    def _parse_quantity(self, quantity: str) -> float:
        """Parse Kubernetes resource quantity to float."""
        if quantity.endswith("m"):
            return float(quantity[:-1]) / 1000.0
        if quantity.endswith("Mi"):
            return float(quantity[:-2]) * 1024 * 1024
        if quantity.endswith("Gi"):
            return float(quantity[:-2]) * 1024 * 1024 * 1024
        try:
            return float(quantity)
        except ValueError:
            return 0.0

    def _fallback_recommendations(self) -> list[dict[str, Any]]:
        """Return sensible defaults when VPA is unavailable."""
        services = [
            "frontend",
            "productcatalogservice",
            "cartservice",
            "checkoutservice",
            "recommendationservice",
        ]
        return [
            {"target": svc, "container": svc, "cpu": 0.25, "memory": 256 * 1024 * 1024}
            for svc in services
        ]

    def format_recommendations(self, recommendations: list[dict[str, Any]]) -> str:
        """Format recommendations as human-readable report."""
        lines = ["VPA Recommendations (fallback — VPA not installed)", "=" * 40]
        if self.enabled:
            lines[0] = "VPA Recommendations"
        for rec in recommendations:
            cpu = rec.get("cpu", 0)
            mem_mb = rec.get("memory", 0) / (1024 * 1024)
            lines.append(f"  {rec.get('target', 'unknown')}: CPU={cpu:.3f} cores, Memory={mem_mb:.0f} Mi")
        return "\n".join(lines)
