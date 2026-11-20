"""Telemetry collector aggregating all metric sources."""

from __future__ import annotations

import math
import time
from typing import Any

from telemetry.schemas.config import TelemetryConfig, load_telemetry
from common.logging import get_logger
from telemetry.prometheus_client.client import PrometheusClient
from telemetry.collectors.vpa import VPARecommender

logger = get_logger(__name__)


def _has_latency_metrics(app_metrics: dict[str, float]) -> bool:
    markers = ("latency_p50", "latency_p95", "latency_p99", "otel_http_latency", "otel_rpc_latency", "probe_latency")
    return any(marker in key and value > 0 for key, value in app_metrics.items() for marker in markers)


class TelemetryCollector:
    """Collect telemetry from Prometheus and Kubernetes."""

    def __init__(
        self,
        config: TelemetryConfig | None = None,
        prometheus: PrometheusClient | None = None,
        vpa: VPARecommender | None = None,
    ) -> None:
        self.config = config or load_telemetry()
        self.prometheus = prometheus or PrometheusClient(self.config)
        self.vpa = vpa or VPARecommender()
        self._prometheus_unavailable = False
        self._network_probe_measurements: list[dict[str, Any]] = []

    async def collect_all(self) -> dict[str, Any]:
        """Collect all configured metric categories."""
        if not await self.prometheus.health_check():
            if not self._prometheus_unavailable:
                logger.warning(
                    "prometheus_unavailable",
                    url=self.prometheus.base_url,
                    hint="Run 'make port-forward' and export CEB_PROMETHEUS_URL=http://localhost:9090",
                )
                self._prometheus_unavailable = True
        else:
            self._prometheus_unavailable = False

        start = time.time()
        node_metrics = await self._collect_category(self.config.node_metrics, "node")
        network_metrics = await self._collect_category(self.config.network_metrics, "network")
        app_metrics = await self._collect_category(self.config.application_metrics, "app")
        if not _has_latency_metrics(app_metrics):
            app_metrics.update(await self._probe_frontend_latency())
        cluster_metrics = await self._collect_category(self.config.cluster_metrics, "cluster")
        vpa_metrics = await self._collect_vpa_metrics()

        latency_matrix = await self._collect_latency_matrix()

        elapsed = time.time() - start
        logger.info("telemetry_collected", elapsed_ms=round(elapsed * 1000, 2))

        return {
            "timestamp": time.time(),
            "collection_latency_ms": elapsed * 1000,
            "node_metrics": node_metrics,
            "network_metrics": {**network_metrics, **latency_matrix},
            # Measured sidecar for MoP: preserve probe semantics and timestamps.
            # Legacy network_metrics and graph features remain unchanged.
            "network_probe_measurements": list(self._network_probe_measurements),
            "application_metrics": app_metrics,
            "cluster_metrics": cluster_metrics,
            "vpa_metrics": vpa_metrics,
        }

    async def _collect_category(
        self,
        metrics: list,
        prefix: str,
    ) -> dict[str, float]:
        """Collect metrics for a category."""
        collected: dict[str, float] = {}
        for metric in metrics:
            try:
                results = await self.prometheus.query(metric.query)
                parsed = PrometheusClient.parse_scalar_results(results)
                for key, value in parsed.items():
                    collected[f"{key}:{metric.name}"] = value
                    collected[metric.name] = value
            except Exception as exc:
                if not self._prometheus_unavailable:
                    logger.debug("metric_collection_error", metric=metric.name, error=str(exc))
                collected[f"{prefix}:{metric.name}"] = 0.0
        return collected

    async def _collect_vpa_metrics(self) -> dict[str, float]:
        """Collect VPA recommendations."""
        vpa_data = await self.vpa.get_recommendations()
        metrics: dict[str, float] = {}
        for rec in vpa_data:
            svc = rec.get("target", rec.get("container", "unknown"))
            if "cpu" in rec:
                metrics[f"{svc}:vpa_cpu_recommendation"] = float(rec["cpu"])
            if "memory" in rec:
                metrics[f"{svc}:vpa_memory_recommendation"] = float(rec["memory"])
        prom_vpa = await self._collect_category(self.config.vpa_metrics, "vpa")
        metrics.update(prom_vpa)
        return metrics

    async def _collect_latency_matrix(self) -> dict[str, float]:
        """Build inter-node latency matrix from network metrics."""
        matrix: dict[str, float] = {}
        self._network_probe_measurements = []
        try:
            results = await self.prometheus.query(
                'probe_duration_seconds{job="network-prober"} * 1000'
            )
            for result in results:
                metric = result.get("metric", {})
                src = metric.get("source", "")
                dst = metric.get("destination", "")
                value = result.get("value", [None, "0"])
                if src and dst:
                    # Only real samples enter the MoP sidecar. In particular,
                    # missing values must not become the legacy zero fallback,
                    # and doubled durations must not be labelled measured RTT.
                    actual = result.get("value")
                    if isinstance(actual, (list, tuple)) and len(actual) >= 2:
                        try:
                            duration = float(actual[1])
                            if isinstance(actual[1], bool) or not math.isfinite(duration) or duration < 0:
                                raise ValueError("invalid probe duration")
                            try:
                                measured_at = float(actual[0])
                                if isinstance(actual[0], bool) or not math.isfinite(measured_at) or measured_at < 0:
                                    measured_at = None
                            except (ValueError, TypeError):
                                measured_at = None
                            self._network_probe_measurements.append({
                                "source_node": str(src), "destination_node": str(dst),
                                "probe_duration_ms": duration, "measured_at": measured_at,
                                "source": "network-prober", "statistic": "single_probe_duration",
                            })
                        except (ValueError, TypeError):
                            pass
                    latency = float(value[1]) if len(value) > 1 else 0.0
                    matrix[f"{src}->{dst}:latency_ms"] = latency
                    matrix[f"{src}->{dst}:rtt_ms"] = latency * 2
        except Exception as exc:
            logger.debug("latency_matrix_fallback", error=str(exc))
        return matrix

    async def _probe_frontend_latency(self) -> dict[str, float]:
        """Active HTTP probe when Prometheus app metrics are missing."""
        from telemetry.schemas.config import get_settings

        settings = get_settings()
        url = settings.frontend_probe_url.rstrip("/")
        try:
            import httpx

            start = time.perf_counter()
            async with httpx.AsyncClient(timeout=3.0, follow_redirects=True) as client:
                response = await client.get(f"{url}/")
                response.raise_for_status()
            latency_ms = (time.perf_counter() - start) * 1000
            return {
                "frontend:probe_latency_ms": latency_ms,
                "probe_latency_ms": latency_ms,
            }
        except Exception as exc:
            logger.debug("frontend_probe_failed", url=url, error=str(exc))
            return {}

    async def health_check(self) -> dict[str, bool]:
        """Check health of telemetry sources."""
        prom_ok = await self.prometheus.health_check()
        return {
            "prometheus": prom_ok,
            "collector": True,
        }
