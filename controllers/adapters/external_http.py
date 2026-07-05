"""HTTP client for external RL controllers (black-box agents)."""

from __future__ import annotations

import time
from typing import Any

import httpx

from controllers.types import ControllerAction, ControllerHealth, Observation


class ExternalHTTPControllerAdapter:
    """Calls POST /act on an external controller endpoint."""

    name: str
    controller_type: str = "external"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.name = str(config.get("controller_name", "External"))
        self.endpoint_url = str(config.get("endpoint_url", "http://localhost:9000/act"))
        self.timeout_ms = int(config.get("timeout_ms", 1000))
        self._connected = False
        self._last_latency_ms = 0.0
        self._last_error = ""

    def connect(self) -> bool:
        try:
            health = self.health()
            self._connected = health.connected
            return self._connected
        except Exception as exc:  # noqa: BLE001
            self._connected = False
            self._last_error = str(exc)
            return False

    def health(self) -> ControllerHealth:
        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_ms / 1000.0) as client:
                base = self.endpoint_url.rsplit("/", 1)[0]
                for path in ("/health", "/"):
                    try:
                        resp = client.get(f"{base}{path}")
                        latency = (time.perf_counter() - start) * 1000
                        self._last_latency_ms = latency
                        if resp.status_code < 500:
                            self._connected = True
                            self._last_error = ""
                            status: str = "connected" if resp.status_code < 400 else "available"
                            return ControllerHealth(
                                connected=resp.status_code < 400,
                                status=status,  # type: ignore[arg-type]
                                message=f"HTTP {resp.status_code}",
                                latency_ms=latency,
                            )
                    except httpx.HTTPError:
                        continue
            self._connected = False
            return ControllerHealth(
                connected=False,
                status="disconnected",
                message="Endpoint unreachable",
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:  # noqa: BLE001
            self._connected = False
            self._last_error = str(exc)
            return ControllerHealth(
                connected=False,
                status="failed",
                message=str(exc),
                latency_ms=(time.perf_counter() - start) * 1000,
            )

    def act(self, observation: Observation) -> ControllerAction:
        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_ms / 1000.0) as client:
                resp = client.post(self.endpoint_url, json=observation.to_payload())
                self._last_latency_ms = (time.perf_counter() - start) * 1000
                resp.raise_for_status()
                data = resp.json()
                return ControllerAction.from_response(data)
        except Exception as exc:  # noqa: BLE001
            self._last_latency_ms = (time.perf_counter() - start) * 1000
            self._last_error = str(exc)
            fallback = str(self.config.get("fallback_policy", "maintain"))
            service = ""
            services = observation.action_space.get("target_services") or []
            if services:
                service = str(services[0])
            return ControllerAction(action=fallback, target_service=service, metadata={"error": str(exc)})

    def shutdown(self) -> None:
        self._connected = False

    def fetch_training_status(self) -> dict[str, Any]:
        """Fetch /health and /checkpoint from the external agent if available."""
        import httpx

        base = self.endpoint_url.rsplit("/", 1)[0]
        status: dict[str, Any] = {"reachable": False, "endpoint": self.endpoint_url}
        try:
            with httpx.Client(timeout=self.timeout_ms / 1000.0) as client:
                health_resp = client.get(f"{base}/health")
                if health_resp.status_code < 400:
                    status.update(health_resp.json())
                    status["reachable"] = True
                try:
                    ckpt_resp = client.get(f"{base}/checkpoint")
                    if ckpt_resp.status_code < 400:
                        status["checkpoint"] = ckpt_resp.json()
                except httpx.HTTPError:
                    pass
        except Exception as exc:  # noqa: BLE001
            status["error"] = str(exc)
        return status
