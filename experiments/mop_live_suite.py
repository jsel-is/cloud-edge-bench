"""Bounded live MEMOIR baseline workloads with MoP shadow and verified outcomes.

Uses the isolated-agent pattern of run_memoir_lipschitz_live.sh, existing traffic
profiles, ControllerManager, SafetyValidator and KubernetesScalingExecutor.
Only frontend replica changes are allowed; existing processes/data are untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import httpx


def fingerprint(deployment):
    return hashlib.sha256(
        json.dumps(
            deployment.spec.template.to_dict(), sort_keys=True, default=str
        ).encode()
    ).hexdigest()


class ScopedReplicaClient:
    """Allow only bounded single-replica patches to the original Deployment UID."""

    def __init__(self, apps, namespace, initial, events, minimum=1, maximum=3):
        self.apps, self.namespace, self.initial = apps, namespace, initial
        self.events, self.minimum, self.maximum = events, minimum, maximum
        self.last_count = initial.spec.replicas

    def list_namespaced_deployment(self, *args, **kwargs):
        return self.apps.list_namespaced_deployment(*args, **kwargs)

    def patch_namespaced_deployment(self, *, name, namespace, body, **kwargs):
        count = body.get("spec", {}).get("replicas")
        if (
            namespace != self.namespace
            or name != self.initial.metadata.name
            or set(body) != {"spec"}
            or set(body["spec"]) != {"replicas"}
            or isinstance(count, bool)
            or not isinstance(count, int)
            or not self.minimum <= count <= self.maximum
        ):
            raise ValueError("Experiment permits bounded frontend replica patches only")
        current = self.apps.read_namespaced_deployment(
            name, namespace, _request_timeout=(2, 5)
        )
        if current.metadata.uid != self.initial.metadata.uid or fingerprint(
            current
        ) != fingerprint(self.initial):
            raise ValueError(
                "Deployment identity/template changed; refusing experiment patch"
            )
        if abs(current.spec.replicas - count) != 1:
            raise ValueError(
                "Expected a single-replica transition from the current live count"
            )
        result = self.apps.patch_namespaced_deployment(
            name=name,
            namespace=namespace,
            body={
                "metadata": {"resourceVersion": current.metadata.resource_version},
                **body,
            },
            _request_timeout=(2, 5),
        )
        self.last_count = result.spec.replicas
        self.events.write(
            {
                "event": "baseline_replica_patch",
                "timestamp": time.time(),
                "deployment": name,
                "uid": current.metadata.uid,
                "before": current.spec.replicas,
                "after": result.spec.replicas,
                "resource_version": result.metadata.resource_version,
            }
        )
        return result


def workload_snapshot(snapshot, namespace):
    services = []
    for s in snapshot.get("services", []):
        cpu = s.get("cpu_limit_millicores") or s.get("cpu_request_millicores")
        mem = s.get("memory_limit_mib") or s.get("memory_request_mib")
        services.append(
            {
                "service": s["name"],
                "running_pods": s["replicas"],
                "pod_count": s["replicas"],
                "avg_cpu_utilization_pct": min(
                    100, (s.get("cpu_usage_millicores") or 0) / cpu * 100
                )
                if cpu
                else 0,
                "avg_memory_utilization_pct": min(
                    100, (s.get("memory_usage_mib") or 0) / mem * 100
                )
                if mem
                else 0,
            }
        )
    return {
        "namespace": namespace,
        "source": "kubernetes",
        "metrics_source": "metrics-server",
        "services": services,
        "pods": [],
        "cluster_nodes": [{"name": n["name"]} for n in snapshot.get("nodes", [])],
    }


class SnapshotAdapters:
    def __init__(self, runner, namespace):
        self.runner, self.namespace = runner, namespace

    def latest(self):
        snapshot = self.runner.latest
        if not snapshot or not 0 <= time.time() - snapshot["observed_at"] <= 30:
            raise ValueError("Fresh complete observation unavailable")
        return snapshot

    async def get_workload_snapshot(self):
        return workload_snapshot(self.latest(), self.namespace)

    async def collect_all(self):
        snapshot = self.latest()
        app = {}
        if snapshot.get("p95_latency_ms") is not None:
            app["frontend:latency_p95"] = snapshot["p95_latency_ms"] / 1000
        measurement = snapshot.get("endpoint_measurement") or {}
        if measurement:
            app["frontend:request_rate"] = measurement["sample_count"] / (
                measurement["window_end"] - measurement["window_start"]
            )
        cluster = {
            f"{s['name']}:deployment_replicas": s["replicas"]
            for s in snapshot["services"]
        }
        node_metrics = {}
        for n in snapshot["nodes"]:
            for resource, unit, key in (
                ("cpu", "millicores", "cpu_utilization"),
                ("memory", "mib", "memory_utilization"),
            ):
                cap, head = (
                    n.get(f"allocatable_{resource}_{unit}"),
                    n.get(f"{resource}_usage_headroom_{unit}"),
                )
                if cap and head is not None:
                    node_metrics[f"{n['name']}:{key}"] = (1 - head / cap) * 100
        return {
            "timestamp": snapshot["observed_at"],
            "mop": snapshot,
            "application_metrics": app,
            "cluster_metrics": cluster,
            "node_metrics": node_metrics,
            "network_metrics": {},
        }


def peer_status(url):
    with urlopen(url.rstrip("/") + "/api/controllers", timeout=3) as response:
        status = json.load(response)
    if status.get("mode") not in (None, "stopped") or any(
        c.get("active") for c in status.get("controllers", [])
    ):
        raise RuntimeError(
            "Another controller is active; refusing concurrent autoscalers"
        )
    return {"selected_id": status.get("selected_id"), "mode": status.get("mode")}


async def wait_agent(port, process):
    async with httpx.AsyncClient(timeout=2) as session:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Isolated agent exited during startup")
            try:
                response = await session.get(f"http://127.0.0.1:{port}/health")
                if response.status_code == 200:
                    return response.json()
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError("Isolated agent did not become healthy")


async def run_case(case, args, suite, raw_apps, initial):
    from controllers.executor import KubernetesScalingExecutor
    from controllers.manager import ControllerManager
    from graph_builder.topology import GraphBuilder
    from papers.memoir.intervention.collection import (
        OutcomeCollectionRunner,
        make_collector,
    )
    from papers.memoir.intervention.logger import InterventionLogger
    from storage.controller_io import ControllerStorage
    from storage.experiment_runtime import set_experiment_runtime
    from telemetry.schemas.config import load_workloads
    from traffic.generator import RealTrafficGenerator

    await asyncio.to_thread(peer_status, args.gui)
    directory = suite / case["name"]
    directory.mkdir()
    agent_data = directory / "agent_data"
    agent_data.mkdir()
    for filename in ("checkpoint.pt", "memory.json"):
        source = args.agent_data / filename
        if source.exists():
            shutil.copy2(source, agent_data / filename)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    env = {
        **os.environ,
        "CEB_MEMOIR_PORT": str(port),
        "CEB_MEMOIR_DATA": str(agent_data),
        "CEB_MEMOIR_LIVE_DIR": str(directory / "live"),
        "CEB_MEMOIR_MOP_ENABLED": "true",
        "CEB_MEMOIR_MOP_MODE": "shadow",
        "CEB_MEMOIR_MOP_ROUTER": "deterministic",
        "CEB_MEMOIR_MOP_TOP_K": "2",
        "CEB_MEMOIR_MOP_SELECTOR": args.selector,
        "CEB_LLM_MODEL": args.llm_model,
        "CEB_LLM_BASE_URL": "http://127.0.0.1:11434",
        "CEB_AGENT_DEVICE": "cpu",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    agent_log = (directory / "agent.log").open("w")
    process = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "uvicorn",
            "papers.memoir.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        stdout=agent_log,
        stderr=subprocess.STDOUT,
    )
    runner = manager = traffic = traffic_task = None
    events = InterventionLogger(directory / "experiment_events.jsonl")
    scope = ScopedReplicaClient(raw_apps, args.namespace, initial, events)
    executor = KubernetesScalingExecutor(scope)
    report = {
        "name": case["name"],
        "profile": case,
        "status": "running",
        "agent_port": port,
        "mop_mode": "shadow",
        "mop_selector": args.selector,
        "allowed_live_actuation": "original MEMOIR replica actions only",
        "replica_bounds": [1, 3],
        "cooldown_seconds": 60,
    }
    (directory / "case.json").write_text(json.dumps(report, indent=2))
    try:
        health = await wait_agent(port, process)
        report["initial_agent_health"] = health
        runner = OutcomeCollectionRunner(
            directory / "verified",
            lambda: make_collector(
                namespace=args.namespace,
                endpoint_service="frontend",
                sla_threshold_ms=args.sla_ms,
                prometheus_service=args.prometheus_service,
                window_seconds=15,
                traffic_service="online-boutique",
            ),
            interval_seconds=2,
            raw_requests=True,
        )
        workload = load_workloads().model_copy(deep=True)
        workload.services["online_boutique"]["endpoints"] = [
            {"path": "/", "weight": 55},
            {"path": "/product/OLJCESPC7Z", "weight": 25},
            {"path": "/cart", "weight": 20},
        ]
        os.environ["CEB_TRAFFIC_BOUTIQUE_URL"] = args.frontend_url
        os.environ["CEB_TRAFFIC_MODE"] = "local"
        random.seed(case["seed"])
        traffic = RealTrafficGenerator(workload)
        total_duration = args.seconds + 110
        traffic_task = asyncio.create_task(
            traffic.run_profile(
                case["profile"],
                case["params"],
                duration=total_duration,
                services=["online-boutique"],
            )
        )
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            snapshot = runner.latest
            if snapshot.get("p95_latency_ms") is not None:
                break
            if traffic_task.done():
                raise RuntimeError(
                    f"Traffic stopped during warmup: {traffic_task.result()}"
                )
            await asyncio.sleep(1)
        else:
            raise TimeoutError("No successful endpoint P95 window after warmup")
        adapters = SnapshotAdapters(runner, args.namespace)
        builder = GraphBuilder()
        manager = ControllerManager(
            storage=ControllerStorage(directory / "manager"),
            workload_inspector=adapters,
            executor=executor,
            observation_encoder=SimpleNamespace(
                build_graph=builder.build_from_telemetry
            ),
        )
        manager.selected_id = "memoir"
        manager.experiment_id = directory.name
        manager.configs["memoir"].update(
            endpoint_url=f"http://127.0.0.1:{port}/act",
            target_namespace=args.namespace,
            target_services=["frontend"],
            target_workloads=[],
            min_replicas=1,
            max_replicas=3,
            observation_type="raw",
            scaling_policy="step",
            timeout_ms=10000,
            cooldown_seconds=60,
            mop_enabled=True,
            mop_collect_outcomes=True,
            mop_sla_threshold_ms=args.sla_ms,
        )
        manager._collector = adapters
        manager._mop_outcome_collector = runner
        manager.mode = "active"
        manager.safety.set_active_controller("memoir")
        manager._plugin = manager._build_plugin("memoir")
        set_experiment_runtime(
            directory.name, "running", base_dir=manager.storage.base_dir
        )
        began, next_progress = time.monotonic(), 0
        errors = []
        while time.monotonic() - began < args.seconds:
            await asyncio.to_thread(peer_status, args.gui)
            try:
                await manager._tick()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                events.write(
                    {
                        "event": "tick_error",
                        "timestamp": time.time(),
                        "error": errors[-1],
                    }
                )
                if len(errors) >= 3:
                    raise RuntimeError("Repeated controller failures")
            elapsed = time.monotonic() - began
            if elapsed >= next_progress:
                print(
                    json.dumps(
                        {
                            "case": case["name"],
                            "elapsed_seconds": round(elapsed),
                            "action": manager.monitor.get("last_action"),
                            "replicas": manager.monitor.get("new_replicas"),
                            "accepted": manager.monitor.get("action_accepted"),
                            "qualified_trials": runner.recorder.eligible,
                        }
                    ),
                    flush=True,
                )
                next_progress += 30
            await asyncio.sleep(
                min(args.interval, max(0.01, args.seconds - (time.monotonic() - began)))
            )
        # Hold the workload steady while collecting the final action's outcome.
        manager.mode = "stopped"
        manager.safety.set_active_controller(None)
        await asyncio.sleep(40)
        report["status"] = "completed"
        report["tick_errors"] = errors
        async with httpx.AsyncClient(timeout=3) as session:
            report["final_agent_health"] = (
                await session.get(f"http://127.0.0.1:{port}/health")
            ).json()
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if manager:
            await manager.stop()
            set_experiment_runtime(
                directory.name,
                "completed" if report["status"] == "completed" else "failed",
                base_dir=manager.storage.base_dir,
            )
        elif runner:
            runner.close()
        if runner:
            await asyncio.to_thread(runner._thread.join, 10)
            report.update(
                qualified_trials=runner.recorder.eligible,
                excluded_trials=runner.recorder.excluded,
                collection_errors=runner.errors,
                dropped_acknowledgements=runner.dropped,
            )
        if traffic:
            traffic.stop()
        if traffic_task:
            report["traffic"] = await traffic_task
        # Restore only the same original Deployment, and only from our last count.
        current = await asyncio.to_thread(
            raw_apps.read_namespaced_deployment, "frontend", args.namespace
        )
        if (
            current.metadata.uid != initial.metadata.uid
            or fingerprint(current) != fingerprint(initial)
            or current.spec.replicas != scope.last_count
        ):
            report["restoration"] = (
                "not_applied: deployment changed outside experiment ownership"
            )
        else:
            from controllers.types import ControllerAction

            while current.spec.replicas != initial.spec.replicas:
                kind = (
                    "scale_down"
                    if current.spec.replicas > initial.spec.replicas
                    else "scale_up"
                )
                desired = current.spec.replicas + (-1 if kind == "scale_down" else 1)
                result = executor.apply(
                    args.namespace,
                    ControllerAction(kind, "frontend"),
                    desired,
                    "MEMOIR experiment cleanup",
                )
                if not result.accepted:
                    report["status"] = "failed"
                    report["error"] = f"Replica restoration failed: {result.reason}"
                    break
                current = await asyncio.to_thread(
                    raw_apps.read_namespaced_deployment, "frontend", args.namespace
                )
            report["restoration"] = f"replicas_restored_to_{initial.spec.replicas}"
        report["final_frontend_replicas"] = current.spec.replicas
        deadline = time.monotonic() + 60
        while (
            current.spec.replicas == initial.spec.replicas
            and time.monotonic() < deadline
        ):
            if (
                current.status.ready_replicas == current.spec.replicas
                and current.status.updated_replicas == current.spec.replicas
                and current.status.available_replicas == current.spec.replicas
            ):
                break
            await asyncio.sleep(1)
            current = await asyncio.to_thread(
                raw_apps.read_namespaced_deployment, "frontend", args.namespace
            )
        if process.poll() is None:
            process.terminate()
            try:
                await asyncio.to_thread(process.wait, 10)
            except subprocess.TimeoutExpired:
                process.kill()
                await asyncio.to_thread(process.wait, 5)
        agent_log.close()
        action_path = directory / "manager/logs/controllers/action_history.csv"
        if action_path.exists():
            with action_path.open() as stream:
                actions = list(csv.DictReader(stream))
            report["action_counts"] = dict(Counter(row["action"] for row in actions))
            report["accepted_replica_changes"] = [
                row
                for row in actions
                if row["accepted"].lower() == "true"
                and row["old_replicas"] != row["new_replicas"]
            ]
        (directory / "case.json").write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                {
                    "case": case["name"],
                    "status": report["status"],
                    "changes": len(report.get("accepted_replica_changes", [])),
                    "qualified_trials": report.get("qualified_trials"),
                    "restoration": report.get("restoration"),
                }
            ),
            flush=True,
        )
    if report["status"] != "completed" or not report.get("restoration", "").startswith(
        "replicas_restored"
    ):
        raise RuntimeError(
            report.get(
                "error", "Experiment cleanup did not establish original ownership/state"
            )
        )
    return report


async def run(args):
    from kubernetes import client, config
    from papers.memoir.intervention.replica_predictor import train

    if args.seconds < 45 or args.interval < 5:
        raise ValueError(
            "At least 45 seconds per case and a 5-second decision interval required"
        )
    if (
        args.selector == "decisions"
        and not os.environ.get("OPENAI_API_KEY", "").strip()
    ):
        raise RuntimeError(
            "Decisions experiments require OPENAI_API_KEY in the environment"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    lock_path = args.output.parent / "mop_live_experiment.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = await asyncio.to_thread(peer_status, args.gui)
        config.load_kube_config()
        api = client.ApiClient()
        apps = client.AppsV1Api(api)
        if (
            client.AutoscalingV2Api(api)
            .list_namespaced_horizontal_pod_autoscaler(args.namespace)
            .items
        ):
            raise RuntimeError(
                "HPA resources present; refusing competing scaling controllers"
            )
        initial = apps.read_namespaced_deployment("frontend", args.namespace)
        if not 1 <= initial.spec.replicas <= 3:
            raise RuntimeError("Starting frontend replicas outside experiment bounds")
        sources = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.agent_data.glob("*")
            if p.name in ("checkpoint.pt", "memory.json")
        }
        cases = [
            {
                "name": "steady",
                "source_scenario": "experiments/normal.yaml",
                "profile": "constant",
                "params": {"users": 5},
                "seed": 42,
            },
            {
                "name": "bursty",
                "source_scenario": "experiments/bursty_service_density_smoke.yaml",
                "profile": "poisson",
                "params": {"lambda": 50, "burst_size": 10},
                "seed": 43,
            },
            {
                "name": "recovery",
                "source_scenario": "experiments/normal.yaml",
                "profile": "constant",
                "params": {"users": 3},
                "seed": 44,
            },
        ]
        reports = []
        try:
            for case in cases:
                reports.append(await run_case(case, args, args.output, apps, initial))
        finally:
            summary = {
                "study": "live_original_MEMOIR_with_MoP_shadow",
                "cases": [
                    json.loads(p.read_text()) for p in args.output.glob("*/case.json")
                ],
                "original_manager": status,
                "source_files_unchanged": all(
                    hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
                    for p, digest in sources.items()
                ),
                "limitations": [
                    "bounded descriptive smoke experiments, not causal QoS/cost improvements",
                    "MoP suggestions never actuated",
                    "CPU/memory allocations unchanged",
                ],
            }
            (args.output / "suite_summary.json").write_text(
                json.dumps(summary, indent=2)
            )
        readiness = train([args.output], args.output / "training_readiness")
        print(
            json.dumps(
                {
                    "suite": str(args.output),
                    "cases": len(reports),
                    "training": readiness["status"],
                    "eligible_trials": readiness["eligible_trials"],
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--namespace", default="cloud-edge-bench")
    parser.add_argument(
        "--agent-data", type=Path, default=Path("storage/logs/agents/memoir")
    )
    parser.add_argument("--gui", default="http://127.0.0.1:8501")
    parser.add_argument("--frontend-url", default="http://127.0.0.1:8880")
    parser.add_argument("--llm-model", default="qwen3:4b")
    parser.add_argument("--sla-ms", type=float, default=200)
    parser.add_argument(
        "--selector", choices=("predictor", "decisions"), default="predictor"
    )
    parser.add_argument(
        "--prometheus-service", default="cloud-edge-bench-kube-prom-prometheus:9090"
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
