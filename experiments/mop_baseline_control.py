"""Read-only live Dreamer control-window smoke: copied checkpoint, no scale writes.

Issues bounded HTTP GET traffic through the Kubernetes service proxy. Uses the
original Dreamer server and safety/executor no-op path. Proposed scaling actions
are explicitly rejected; this cannot establish scale-up/down effectiveness.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import time
import uuid
from collections import Counter
from pathlib import Path
from urllib.request import urlopen


class ReadOnlyAppsClient:
    """Block writes even if replica counts change between executor reads."""

    def __init__(self, apps):
        self.apps = apps

    def list_namespaced_deployment(self, *args, **kwargs):
        return self.apps.list_namespaced_deployment(*args, **kwargs)

    def patch_namespaced_deployment(self, *args, **kwargs):
        raise RuntimeError("Scale writes are prohibited in this control experiment")


async def run(args) -> dict:
    from kubernetes import client, config

    from controllers.executor import KubernetesScalingExecutor
    from controllers.safety import SafetyValidator, resolve_replicas
    from controllers.types import ControllerAction
    from papers.memoir.intervention.collection import make_collector
    from papers.memoir.intervention.outcomes import (
        ExecutionAcknowledgement,
        VerifiedOutcomeRecorder,
    )
    from traffic.generator import RealTrafficGenerator
    from traffic.measurements import REQUEST_MEASUREMENTS

    if args.seconds < 30 or args.window_seconds < 5 or args.request_interval < 0.05:
        raise ValueError(
            "At least 30 seconds, a 5-second window and request interval >= 50 ms required"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.checkpoint.resolve()
    agent_dir = args.output / "agent"
    agent_dir.mkdir()
    shutil.copy2(source, agent_dir / "checkpoint.pt")
    os.environ["CEB_MEMOIR_DATA"] = str(agent_dir)
    os.environ["CEB_MEMOIR_LIVE_DIR"] = str(args.output / "agent_live")
    os.environ["CEB_MEMOIR_MOP_ENABLED"] = "true"
    os.environ["CEB_AGENT_DEVICE"] = "cpu"
    # Read cached guidance without changing the existing live agent or manager.
    with urlopen(args.agent_health, timeout=3) as response:
        health = json.load(response)
    import papers.memoir.server as server
    from papers.memoir.guidance import StrategicGuidance

    server._controller.load(
        str(agent_dir / "checkpoint.pt")
    )  # fail visibly on incompatibility
    server._supervisor._last_guidance = StrategicGuidance.from_dict(health["guidance"])
    server._supervisor._last_ts = time.time() + args.seconds
    config.load_kube_config()
    api = client.ApiClient()
    if args.endpoint_port is None:
        service = client.CoreV1Api(api).read_namespaced_service(
            args.endpoint_service, args.namespace, _request_timeout=(2, 5)
        )
        if len(service.spec.ports) != 1:
            raise ValueError(
                "Specify --endpoint-port for a Service exposing multiple ports"
            )
        args.endpoint_port = service.spec.ports[0].port
    executor = KubernetesScalingExecutor(ReadOnlyAppsClient(client.AppsV1Api(api)))
    initial_replicas = executor.get_replicas(args.namespace, args.endpoint_service)
    if initial_replicas < 1:
        raise ValueError("Endpoint Deployment must exist with at least one replica")
    safety = SafetyValidator()
    safety.set_active_controller("memoir")
    traffic_key = f"{args.endpoint_service}-kubernetes-api-proxy-control"
    REQUEST_MEASUREMENTS.enable()
    generator = RealTrafficGenerator()
    collector = make_collector(
        namespace=args.namespace,
        endpoint_service=args.endpoint_service,
        sla_threshold_ms=args.sla_ms,
        prometheus_service=args.prometheus_service,
        window_seconds=args.window_seconds,
        traffic_service=traffic_key,
    )
    recorder = VerifiedOutcomeRecorder(args.output / "verified", settle_seconds=5)
    stop = asyncio.Event()
    http_counts = Counter()
    http_errors = Counter()
    actions = Counter()
    accepted_controls = 0

    def get_endpoint():
        path = f"/api/v1/namespaces/{args.namespace}/services/{args.endpoint_service}:{args.endpoint_port}/proxy/"
        response = api.call_api(
            path,
            "GET",
            auth_settings=["BearerToken"],
            _preload_content=False,
            _return_http_data_only=True,
            _request_timeout=(2, 5),
        )
        try:
            response.read()
            return response.status < 500
        finally:
            response.release_conn()

    async def traffic():
        while not stop.is_set():
            started = time.perf_counter()
            try:
                ok = await asyncio.to_thread(get_endpoint)
            except Exception as exc:
                ok = False
                http_errors[
                    f"{type(exc).__name__}: {getattr(exc, 'reason', str(exc))[:120]}"
                ] += 1
            latency = (time.perf_counter() - started) * 1000
            http_counts["success" if ok else "failed"] += 1
            await generator._record_request(traffic_key, ok, latency_ms=latency)
            await asyncio.sleep(args.request_interval)

    task = asyncio.create_task(traffic())
    started = time.monotonic()
    observations = 0
    try:
        while time.monotonic() - started < args.seconds:
            observed = await collector.collect()
            observed["collection_run_id"] = args.output.name
            observed["recent_interventions"] = []
            recorder.observe(observed)
            observations += 1
            if observed.get("p95_latency_ms") is None:
                await asyncio.sleep(2)
                continue
            rows = []
            for svc in observed["services"]:
                cpu_base = svc.get("cpu_limit_millicores") or svc.get(
                    "cpu_request_millicores"
                )
                mem_base = svc.get("memory_limit_mib") or svc.get("memory_request_mib")
                rows.append(
                    {
                        "name": svc["name"],
                        "running_pods": svc["replicas"],
                        "cpu_pct": min(
                            100, (svc.get("cpu_usage_millicores") or 0) / cpu_base * 100
                        )
                        if cpu_base
                        else 0,
                        "memory_pct": min(
                            100, (svc.get("memory_usage_mib") or 0) / mem_base * 100
                        )
                        if mem_base
                        else 0,
                    }
                )
            legacy_nodes = []
            for node in observed["nodes"]:
                cap, mem = (
                    node.get("allocatable_cpu_millicores"),
                    node.get("allocatable_memory_mib"),
                )
                cpu_head, mem_head = (
                    node.get("cpu_usage_headroom_millicores"),
                    node.get("memory_usage_headroom_mib"),
                )
                legacy_nodes.append(
                    {
                        "cpu_pct": (1 - cpu_head / cap) * 100
                        if cap and cpu_head is not None
                        else None,
                        "memory_pct": (1 - mem_head / mem) * 100
                        if mem and mem_head is not None
                        else None,
                    }
                )
            observation = {
                "metadata": {
                    "services": rows,
                    "nodes": legacy_nodes,
                    "mop": observed,
                    "sla": {
                        "p95_latency_ms": observed["p95_latency_ms"],
                        "success_rate_pct": 100,
                    },
                }
            }
            space = {
                "target_services": [args.endpoint_service],
                "min_replicas": 1,
                "max_replicas": max(initial_replicas, 2),
            }
            response = server.act(
                server.ActRequest(
                    experiment_id=args.output.name,
                    observation=observation,
                    action_space=space,
                )
            )
            action = ControllerAction.from_response(response)
            actions[action.action] += 1
            current = executor.get_replicas(args.namespace, action.target_service)
            desired = resolve_replicas(
                action, current, space["min_replicas"], space["max_replicas"]
            )
            workloads = {
                "namespace": args.namespace,
                "services": [
                    {"service": args.endpoint_service, "running_pods": current}
                ],
            }
            validation = safety.validate(
                action,
                {"target_namespace": args.namespace, **space},
                workloads,
                current,
                desired,
                "memoir",
                "active",
            )
            accepted = False
            reply = "read_only_control_rejected_scale"
            if action.action == "maintain" and desired == current and validation.valid:
                # Strict guard: the real executor's unchanged no-op branch only.
                result = executor.apply(
                    args.namespace, action, current, "MEMOIR read-only control"
                )
                accepted, reply = result.accepted, result.k8s_response
                accepted_controls += int(accepted)
            recorder.acknowledge(
                ExecutionAcknowledgement(
                    uuid.uuid4().hex,
                    uuid.uuid4().hex,
                    args.output.name,
                    time.time(),
                    args.endpoint_service,
                    action.action,
                    current,
                    desired,
                    accepted,
                    False,
                    "memoir",
                    args.endpoint_service,
                    reply,
                    action.metadata,
                ),
                observed,
            )
            await asyncio.sleep(2)
    finally:
        stop.set()
        await task
        recorder.close()
        REQUEST_MEASUREMENTS.disable()
        if server._mop_runner is not None:
            server._mop_runner.close()
        server._save_all()
    report = {
        "study": "live_read_only_dreamer_maintain_control",
        "observations": observations,
        "http_requests": dict(http_counts),
        "http_error_types": dict(http_errors),
        "dreamer_action_counts": dict(actions),
        "accepted_maintain_controls": accepted_controls,
        "eligible_trials": recorder.eligible,
        "excluded_trials": recorder.excluded,
        "scale_writes_permitted": False,
        "initial_replicas": initial_replicas,
        "final_replicas": executor.get_replicas(args.namespace, args.endpoint_service),
        "checkpoint_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "measurement_route": "Kubernetes service API proxy; includes API-proxy transport overhead",
        "sla_threshold_ms": args.sla_ms,
        "limitation": "Maintain controls only; no scale-up/down effectiveness or QoS improvement established",
    }
    (args.output / "control_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("storage/logs/agents/memoir/checkpoint.pt"),
    )
    parser.add_argument("--agent-health", default="http://127.0.0.1:9005/health")
    parser.add_argument("--namespace", default="cloud-edge-bench")
    parser.add_argument("--endpoint-service", default="frontend")
    parser.add_argument("--endpoint-port", type=int)
    parser.add_argument(
        "--prometheus-service", default="cloud-edge-bench-kube-prom-prometheus:9090"
    )
    parser.add_argument("--sla-ms", type=float, default=200)
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--window-seconds", type=int, default=5)
    parser.add_argument("--request-interval", type=float, default=0.1)
    print(json.dumps(asyncio.run(run(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
