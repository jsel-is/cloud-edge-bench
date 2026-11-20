"""Opt-in bounded request measurements, independent of experiment consume buffers."""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque


class RequestMeasurements:
    def __init__(self, capacity: int = 20_000):
        if capacity < 1:
            raise ValueError("Measurement capacity must be positive")
        self._samples = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._consumers = 0
        self._started_at = None
        self._last_dropped_at = None

    @property
    def enabled(self):
        return self._consumers > 0

    def enable(self, *, timestamp: float | None = None):
        with self._lock:
            if self._consumers == 0:
                self._samples.clear()
                self._started_at = time.time() if timestamp is None else timestamp
                self._last_dropped_at = None
            self._consumers += 1

    def disable(self):
        with self._lock:
            self._consumers = max(0, self._consumers - 1)

    def record(
        self,
        service: str,
        latency_ms: float,
        ok: bool,
        *,
        timestamp: float | None = None,
        stream_id: str = "unspecified",
    ):
        if not self.enabled or not math.isfinite(latency_ms) or latency_ms < 0:
            return
        timestamp = time.time() if timestamp is None else timestamp
        if not math.isfinite(timestamp) or timestamp < 0:
            return
        with self._lock:
            if len(self._samples) == self._samples.maxlen:
                self._last_dropped_at = self._samples[0][0]
            self._samples.append((timestamp, service, latency_ms, bool(ok), stream_id))

    def measurement(
        self,
        service: str,
        endpoint_service: str,
        *,
        window_seconds: float = 60,
        min_samples: int = 20,
        timestamp: float | None = None,
    ) -> dict | None:
        now = time.time() if timestamp is None else timestamp
        start = now - window_seconds
        with self._lock:
            if (
                not self.enabled
                or self._started_at is None
                or self._started_at > start
                or (
                    self._last_dropped_at is not None and self._last_dropped_at >= start
                )
            ):
                return None
            samples = [
                item
                for item in self._samples
                if item[1] == service and start <= item[0] <= now
            ]
        if len(samples) < min_samples:
            return None
        streams = {s[4] for s in samples}
        if len(streams) != 1:
            return None  # mixed experiment streams cannot label one intervention
        values = sorted(item[2] for item in samples)
        index = (len(values) - 1) * 0.95
        lo, hi = math.floor(index), math.ceil(index)
        p95 = values[lo] + (values[hi] - values[lo]) * (index - lo)
        failed = sum(not s[3] for s in samples)
        return {
            "measurement_id": uuid.uuid4().hex,
            "endpoint_service": endpoint_service,
            "p95_latency_ms": p95 if failed == 0 else None,
            "attempt_duration_p95_ms": p95,
            "sample_count": len(samples),
            "failed_requests": failed,
            "earliest_request_start": min(s[0] - s[2] / 1000 for s in samples),
            "traffic_stream_id": next(iter(streams)),
            "window_start": start,
            "window_end": now,
            "source": "traffic_generator_requests",
            "metric": "raw_http_request_duration_ms",
            "selector": f"traffic_service={service}",
        }


REQUEST_MEASUREMENTS = RequestMeasurements()
