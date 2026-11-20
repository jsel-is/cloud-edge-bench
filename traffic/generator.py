"""Async HTTP traffic generator driven by traffic/profiles/workloads.yaml."""

from __future__ import annotations

import asyncio
import math
import random
import threading
import time
import uuid
from collections import deque
from typing import Any

import httpx

from common.logging import get_logger
from traffic.service_catalog import TrafficTarget, build_targets, targets_summary
from traffic.measurements import REQUEST_MEASUREMENTS
from telemetry.schemas.config import WorkloadConfig, load_workloads

logger = get_logger(__name__)

# Keep enough recent request latencies for interval p95 during experiment sampling.
_LATENCY_BUFFER_MAX = 20_000


class RealTrafficGenerator:
    """Generate real HTTP load against configured microservices."""

    def __init__(self, config: WorkloadConfig | None = None) -> None:
        self.config = config or load_workloads()
        self._running = False
        self._current_users = 0
        self._worker_tasks: dict[int, asyncio.Task[None]] = {}
        self._next_worker_id = 0
        self._stats_lock = asyncio.Lock()
        self._latency_lock = threading.Lock()
        self._requests_total = 0
        self._requests_ok = 0
        self._requests_failed = 0
        self._by_service: dict[str, dict[str, int]] = {}
        self._latency_ms: deque[float] = deque(maxlen=_LATENCY_BUFFER_MAX)
        self._latency_by_service: dict[str, deque[float]] = {}
        self._measurement_stream_id = uuid.uuid4().hex

    async def run_profile(
        self,
        profile_name: str,
        params: dict[str, Any] | None = None,
        duration: int = 600,
        services: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run a traffic profile with real HTTP requests."""
        params = params or {}
        services = services or ["online-boutique"]
        profiles = self.config.profiles
        profile = dict(profiles.get(profile_name, {"type": profile_name}))
        profile.update(params)

        targets = build_targets(services, self.config)
        if not targets:
            logger.warning("traffic_no_targets", services=services)
            return {
                "profile": profile_name,
                "duration": duration,
                "traffic_enabled": False,
                "targets": [],
                "requests_total": 0,
            }

        reachable = await self._probe_targets(targets)
        if not reachable:
            logger.error("traffic_no_reachable_targets", attempted=targets_summary(targets))
            return {
                "profile": profile_name,
                "duration": duration,
                "traffic_enabled": False,
                "targets": targets_summary(targets),
                "requests_total": 0,
                "error": "No reachable microservice endpoints. Run make port-forward and enable workloads.",
            }

        profile_type = profile.get("type", profile_name)
        self._running = True
        self._reset_stats()
        start = time.time()
        history: list[dict[str, Any]] = []

        logger.info(
            "traffic_started",
            profile=profile_name,
            type=profile_type,
            duration=duration,
            targets=targets_summary(reachable),
        )

        scaler_task = asyncio.create_task(
            self._scale_workers(profile_type, profile, start, reachable)
        )

        try:
            while self._running and (time.time() - start) < duration:
                elapsed = time.time() - start
                users = self._compute_users(profile_type, profile, elapsed)
                self._current_users = users
                history.append(
                    {
                        "timestamp": time.time(),
                        "users": users,
                        "active_workers": len(self._worker_tasks),
                        "elapsed": elapsed,
                        "requests_total": self._requests_total,
                    }
                )
                await asyncio.sleep(2)
        finally:
            self._running = False
            scaler_task.cancel()
            try:
                await scaler_task
            except asyncio.CancelledError:
                pass
            await self._stop_workers()

        summary = {
            "profile": profile_name,
            "duration": duration,
            "traffic_enabled": True,
            "targets": targets_summary(reachable),
            "samples": len(history),
            "peak_users": max((h["users"] for h in history), default=0),
            "avg_users": sum(h["users"] for h in history) / max(len(history), 1),
            "requests_total": self._requests_total,
            "requests_ok": self._requests_ok,
            "requests_failed": self._requests_failed,
            "by_service": self._by_service,
            "history": history,
        }
        logger.info(
            "traffic_completed",
            profile=profile_name,
            requests=self._requests_total,
            ok=self._requests_ok,
            failed=self._requests_failed,
        )
        return summary

    def stop(self) -> None:
        self._running = False

    def _reset_stats(self) -> None:
        self._measurement_stream_id = uuid.uuid4().hex
        self._requests_total = 0
        self._requests_ok = 0
        self._requests_failed = 0
        self._by_service = {}
        with self._latency_lock:
            self._latency_ms.clear()
            self._latency_by_service.clear()

    def consume_latency_samples(self) -> list[float]:
        """Return and clear request latencies accumulated since the last consume."""
        with self._latency_lock:
            samples = list(self._latency_ms)
            self._latency_ms.clear()
            return samples

    def peek_latency_samples(self) -> list[float]:
        """Return a copy of buffered request latencies without clearing."""
        with self._latency_lock:
            return list(self._latency_ms)

    async def _probe_targets(self, targets: list[TrafficTarget]) -> list[TrafficTarget]:
        reachable: list[TrafficTarget] = []
        timeout = httpx.Timeout(4.0, connect=3.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            for target in targets:
                url = f"{target.host}{target.endpoints[0].path}"
                try:
                    response = await client.get(url)
                    if response.status_code < 500:
                        reachable.append(target)
                        logger.info("traffic_target_ok", service=target.name, url=url, status=response.status_code)
                    else:
                        logger.warning("traffic_target_bad_status", service=target.name, status=response.status_code)
                except Exception as exc:
                    logger.warning("traffic_target_unreachable", service=target.name, host=target.host, error=str(exc))
        return reachable

    async def _scale_workers(
        self,
        profile_type: str,
        profile: dict[str, Any],
        start: float,
        targets: list[TrafficTarget],
    ) -> None:
        while self._running:
            elapsed = time.time() - start
            target_users = max(1, self._compute_users(profile_type, profile, elapsed))
            self._current_users = target_users

            while len(self._worker_tasks) < target_users and self._running:
                worker_id = self._next_worker_id
                self._next_worker_id += 1
                self._worker_tasks[worker_id] = asyncio.create_task(
                    self._user_loop(worker_id, targets)
                )

            while len(self._worker_tasks) > target_users:
                worker_id, task = self._worker_tasks.popitem()
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            await asyncio.sleep(1)

    async def _stop_workers(self) -> None:
        tasks = list(self._worker_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._worker_tasks.clear()

    async def _user_loop(self, worker_id: int, targets: list[TrafficTarget]) -> None:
        timeout = httpx.Timeout(10.0, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            while self._running:
                target = random.choice(targets)
                endpoint = self._pick_endpoint(target)
                url = f"{target.host}{endpoint.path}"
                started = time.perf_counter()
                try:
                    response = await client.get(url)
                    ok = response.status_code < 500
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    await self._record_request(target.name, ok, latency_ms=latency_ms)
                except Exception:
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    await self._record_request(target.name, False, latency_ms=latency_ms)
                await asyncio.sleep(random.uniform(0.4, 1.8))

    async def _record_request(
        self,
        service: str,
        ok: bool,
        latency_ms: float | None = None,
    ) -> None:
        async with self._stats_lock:
            self._requests_total += 1
            if ok:
                self._requests_ok += 1
            else:
                self._requests_failed += 1
            bucket = self._by_service.setdefault(service, {"ok": 0, "failed": 0})
            if ok:
                bucket["ok"] += 1
            else:
                bucket["failed"] += 1
            if latency_ms is not None and latency_ms >= 0:
                with self._latency_lock:
                    self._latency_ms.append(float(latency_ms))
                    svc_buf = self._latency_by_service.setdefault(
                        service, deque(maxlen=_LATENCY_BUFFER_MAX)
                    )
                    svc_buf.append(float(latency_ms))
                if REQUEST_MEASUREMENTS.enabled:
                    REQUEST_MEASUREMENTS.record(service, float(latency_ms), ok, stream_id=self._measurement_stream_id)

    @staticmethod
    def _pick_endpoint(target: TrafficTarget) -> Any:
        weights = [ep.weight for ep in target.endpoints]
        return random.choices(target.endpoints, weights=weights, k=1)[0]

    def _compute_users(self, profile_type: str, profile: dict[str, Any], elapsed: float) -> int:
        if profile_type == "constant":
            return int(profile.get("users", 50))

        if profile_type == "random":
            return random.randint(
                int(profile.get("min_users", 10)),
                int(profile.get("max_users", 100)),
            )

        if profile_type == "burst":
            base = int(profile.get("base_users", profile.get("users", 30)))
            multiplier = int(profile.get("burst_multiplier", 0))
            burst_users = int(profile.get("burst_users", base * multiplier if multiplier else base * 5))
            interval = float(profile.get("burst_interval", 60))
            burst_dur = float(profile.get("burst_duration", 15))
            cycle = elapsed % interval
            return burst_users if cycle < burst_dur else base

        if profile_type == "flash_crowd":
            base = int(profile.get("base_users", 20))
            peak = int(profile.get("peak_users", 500))
            ramp = float(profile.get("ramp_seconds", 30))
            hold = float(profile.get("hold_seconds", 120))
            decay = float(profile.get("decay_seconds", 60))
            if elapsed < ramp:
                return int(base + (peak - base) * (elapsed / ramp))
            if elapsed < ramp + hold:
                return peak
            if elapsed < ramp + hold + decay:
                progress = (elapsed - ramp - hold) / decay
                return int(peak - (peak - base) * progress)
            return base

        if profile_type == "sinusoidal":
            min_u = int(profile.get("min_users", 20))
            max_u = int(profile.get("max_users", 200))
            period = float(profile.get("period_seconds", 120))
            mid = (min_u + max_u) / 2
            amp = (max_u - min_u) / 2
            return max(1, int(mid + amp * math.sin(2 * math.pi * elapsed / period)))

        if profile_type == "poisson":
            lam = float(profile.get("lambda", 50))
            burst = int(profile.get("burst_size", 10))
            if random.random() < lam / 100:
                return burst
            return random.randint(1, max(1, burst // 2))

        if profile_type == "diurnal":
            peak = int(profile.get("peak_users", 150))
            trough = int(profile.get("trough_users", 20))
            period = float(profile.get("period_hours", 24)) * 3600
            mid = (peak + trough) / 2
            amp = (peak - trough) / 2
            return max(1, int(mid + amp * math.sin(2 * math.pi * elapsed / period - math.pi / 2)))

        if profile_type == "seasonal":
            base = int(profile.get("base_users", 50))
            amp = int(profile.get("amplitude", 100))
            daily = float(profile.get("daily_period_hours", 24)) * 3600
            weekly_amp = int(profile.get("weekly_amplitude", 30))
            daily_component = amp * math.sin(2 * math.pi * elapsed / daily)
            weekly_component = weekly_amp * math.sin(2 * math.pi * elapsed / (daily * 7))
            return max(1, int(base + daily_component + weekly_component))

        return int(profile.get("users", 50))
