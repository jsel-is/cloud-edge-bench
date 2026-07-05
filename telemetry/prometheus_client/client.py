"""Prometheus query client."""

from __future__ import annotations

from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from telemetry.schemas.config import TelemetryConfig, load_telemetry
from common.logging import get_logger

logger = get_logger(__name__)


class PrometheusClient:
    """Async client for Prometheus HTTP API."""

    def __init__(self, config: TelemetryConfig | None = None) -> None:
        self.config = config or load_telemetry()
        self.base_url = self.config.prometheus_url.rstrip("/")
        self.timeout = float(self.config.query_timeout.rstrip("s"))

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    async def query(self, promql: str) -> list[dict[str, Any]]:
        """Execute instant PromQL query."""
        url = f"{self.base_url}/api/v1/query"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(url, params={"query": promql})
            response.raise_for_status()
            data = response.json()
            if data.get("status") != "success":
                logger.warning("prometheus_query_failed", query=promql, status=data.get("status"))
                return []
            return data.get("data", {}).get("result", [])

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    async def query_range(
        self,
        promql: str,
        start: float,
        end: float,
        step: str = "5s",
    ) -> list[dict[str, Any]]:
        """Execute range PromQL query."""
        url = f"{self.base_url}/api/v1/query_range"
        params = {"query": promql, "start": start, "end": end, "step": step}
        async with httpx.AsyncClient(timeout=self.timeout * 3) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            if data.get("status") != "success":
                return []
            return data.get("data", {}).get("result", [])

    async def health_check(self) -> bool:
        """Check Prometheus availability."""
        try:
            url = f"{self.base_url}/-/healthy"
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
                return response.status_code == 200
        except httpx.HTTPError:
            return False

    @staticmethod
    def parse_scalar_results(results: list[dict[str, Any]]) -> dict[str, float]:
        """Parse instant query results into label->value mapping."""
        parsed: dict[str, float] = {}
        for result in results:
            metric = result.get("metric", {})
            value = result.get("value", [None, "0"])
            val = float(value[1]) if len(value) > 1 else 0.0
            label_parts = []
            for key in ("node", "instance", "service", "service_name", "rpc_service", "deployment", "pod"):
                if key in metric:
                    label_parts.append(metric[key])
            if label_parts:
                key = ":".join(label_parts[:2]) if len(label_parts) > 1 else label_parts[0]
            else:
                key = metric.get("__name__", "unknown")
            parsed[key] = val
        return parsed
