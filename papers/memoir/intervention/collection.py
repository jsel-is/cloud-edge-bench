"""Bounded background acquisition and standalone read-only collection command."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path

from .acquisition import (
    CompleteObservationCollector,
    KubernetesPrometheus,
    KubernetesResources,
)
from .logger import InterventionLogger
from .outcomes import ExecutionAcknowledgement, VerifiedOutcomeRecorder


def make_collector(
    *,
    namespace: str,
    endpoint_service: str,
    sla_threshold_ms: float,
    prometheus_service: str | None = None,
    prometheus_url: str | None = None,
    window_seconds: int = 60,
    traffic_service: str | None = None,
) -> CompleteObservationCollector:
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    api = client.ApiClient()
    resources = KubernetesResources(
        client.CoreV1Api(api),
        client.CustomObjectsApi(api),
        client.AppsV1Api(api),
        namespace,
    )
    if prometheus_service:
        prometheus = KubernetesPrometheus(api, namespace, prometheus_service)
    else:
        from telemetry.prometheus_client.client import PrometheusClient
        from telemetry.schemas.config import load_telemetry

        cfg = load_telemetry()
        if prometheus_url:
            cfg.prometheus_url = prometheus_url
        cfg.query_timeout = "3s"
        prometheus = PrometheusClient(cfg)
    raw_provider = None
    if traffic_service:
        from traffic.measurements import REQUEST_MEASUREMENTS

        def raw_provider():
            return REQUEST_MEASUREMENTS.measurement(
                traffic_service, endpoint_service, window_seconds=window_seconds
            )

    return CompleteObservationCollector(
        resources,
        prometheus,
        endpoint_service=endpoint_service,
        sla_threshold_ms=sla_threshold_ms,
        window_seconds=window_seconds,
        raw_endpoint_provider=raw_provider,
    )


class OutcomeCollectionRunner:
    """One acquisition worker; submission and latest-snapshot reads do no network I/O."""

    def __init__(
        self,
        directory: Path,
        collector_factory,
        *,
        interval_seconds: float = 5,
        queue_capacity: int = 64,
        settle_seconds: float = 15,
        raw_requests: bool = False,
    ):
        if interval_seconds <= 0 or queue_capacity < 1:
            raise ValueError("Positive collection interval and queue capacity required")
        self.directory, self.factory, self.interval = (
            directory,
            collector_factory,
            interval_seconds,
        )
        self._queue = queue.Queue(maxsize=queue_capacity)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: dict = {}
        self.dropped = self.errors = self.observed = 0
        self.recorder = VerifiedOutcomeRecorder(
            directory, settle_seconds=settle_seconds
        )
        self.events = InterventionLogger(directory / "events.jsonl")
        self.raw_requests = raw_requests
        if raw_requests:
            from traffic.measurements import REQUEST_MEASUREMENTS

            REQUEST_MEASUREMENTS.enable()
        self._thread = threading.Thread(
            target=self._run, name="memoir-verified-outcomes", daemon=True
        )
        self._thread.start()

    @property
    def latest(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._latest)

    def acknowledge(self, ack: ExecutionAcknowledgement, before: dict) -> bool:
        if self._stop.is_set():
            return False
        try:
            self._queue.put_nowait((ack, copy.deepcopy(before)))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self) -> None:
        async def run():
            collector = self.factory()
            while not self._stop.is_set():
                started = time.monotonic()
                try:
                    while True:
                        try:
                            ack, before = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        try:
                            self.recorder.acknowledge(ack, before)
                        finally:
                            self._queue.task_done()
                    snapshot = await collector.collect()
                    snapshot["collection_run_id"] = self.directory.name
                    # Dropped execution messages make attribution uncertain.
                    snapshot["execution_queue_dropped"] = self.dropped
                    if self.dropped:
                        for pending in self.recorder.pending.values():
                            pending["record"]["exclusion_reasons"].append(
                                "execution_queue_overflow"
                            )
                    self.recorder.observe(snapshot)
                    with self._lock:
                        self._latest = snapshot
                    self.observed += 1
                except Exception as exc:
                    self.errors += 1
                    self.events.write(
                        {
                            "event": "collection_error",
                            "timestamp": time.time(),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                # No blocking sleep on the controller thread.
                remaining = max(0.01, self.interval - (time.monotonic() - started))
                while remaining > 0 and not self._stop.is_set():
                    delay = min(0.1, remaining)
                    await asyncio.sleep(delay)
                    remaining -= delay
            while not self._queue.empty():
                ack, before = self._queue.get_nowait()
                self.recorder.acknowledge(ack, before)
                self._queue.task_done()
            self.recorder.close()

        try:
            asyncio.run(run())
        except Exception as exc:
            self.errors += 1
            self.events.write(
                {
                    "event": "collection_worker_failed",
                    "timestamp": time.time(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            if self.raw_requests:
                from traffic.measurements import REQUEST_MEASUREMENTS

                REQUEST_MEASUREMENTS.disable()

    def close(self) -> None:
        self._stop.set()


def start_for_manager(config: dict, base_dir: Path) -> OutcomeCollectionRunner:
    """Called only for explicitly enabled MEMOIR outcome collection."""
    threshold = config.get("mop_sla_threshold_ms")
    if threshold is None:
        raise ValueError("mop_sla_threshold_ms must be explicit for outcome collection")
    root = Path(os.environ.get("CEB_MEMOIR_DATA", str(base_dir / "logs/agents/memoir")))
    directory = root / "mop" / f"verified_baseline_{uuid.uuid4().hex}"
    return OutcomeCollectionRunner(
        directory,
        lambda: make_collector(
            namespace=config.get("target_namespace", "cloud-edge-bench"),
            endpoint_service=config.get("mop_endpoint_service", "frontend"),
            sla_threshold_ms=threshold,
            prometheus_service=config.get("mop_prometheus_service"),
            prometheus_url=config.get("mop_prometheus_url"),
            window_seconds=config.get("mop_measurement_window_seconds", 60),
            traffic_service=config.get("mop_traffic_service"),
        ),
        interval_seconds=config.get("mop_collection_interval_seconds", 5),
        raw_requests=bool(config.get("mop_traffic_service")),
    )


async def collect_read_only(args) -> dict:
    if args.seconds <= 0 or args.interval <= 0:
        raise ValueError("Positive collection duration and interval required")
    args.output.mkdir(parents=True, exist_ok=False)
    collector = make_collector(
        namespace=args.namespace,
        endpoint_service=args.endpoint_service,
        sla_threshold_ms=args.sla_ms,
        prometheus_service=args.prometheus_service,
        prometheus_url=args.prometheus_url,
        window_seconds=args.window_seconds,
    )
    recorder = VerifiedOutcomeRecorder(args.output)
    began = time.monotonic()
    snapshots = []
    while True:
        snapshot = await collector.collect()
        snapshot["collection_run_id"] = args.output.name
        recorder.observe(snapshot)
        snapshots.append(snapshot)
        if time.monotonic() - began >= args.seconds:
            break
        await asyncio.sleep(
            min(args.interval, max(0.01, args.seconds - (time.monotonic() - began)))
        )
    recorder.close()
    report = {
        "mode": "read_only_no_interventions",
        "observations": len(snapshots),
        "verified_executions": 0,
        "training_eligible_trials": 0,
        "endpoint_p95_observations": sum(
            s.get("p95_latency_ms") is not None for s in snapshots
        ),
        "latest_node_count": len(snapshots[-1]["nodes"]),
        "latest_service_count": len(snapshots[-1]["services"]),
        "network_sample_count": sum(
            len(s["network_latency_samples"]) for s in snapshots
        ),
        "missing_requirements": [
            "verified_original_dreamer_executions_and_followup_outcomes"
        ],
    }
    if not report["endpoint_p95_observations"]:
        report["missing_requirements"].append(
            "endpoint_latency_histogram_with_request_count"
        )
    (args.output / "collection_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory; existing paths refused",
    )
    parser.add_argument("--namespace", default="cloud-edge-bench")
    parser.add_argument("--endpoint-service", required=True)
    parser.add_argument("--sla-ms", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument(
        "--prometheus-service", help="Kubernetes service[:port] for API-proxy access"
    )
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(collect_read_only(args)), indent=2))


if __name__ == "__main__":
    main()
