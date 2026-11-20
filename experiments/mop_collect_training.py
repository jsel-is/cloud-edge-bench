"""Long original-MEMOIR replica collection; one CSV across all five scenarios.

Opt-in live runner. Original Dreamer/LLM act through the existing manager and
safety validator. MoP stays shadow-only. Owns only temporary Chaos Mesh CRDs,
TeaStore startup replicas, loopback port-forwards, and a cloned agent directory.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import hashlib
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx

from experiments.mop_live_suite import (
    ScopedReplicaClient, SnapshotAdapters, fingerprint, peer_status, wait_agent,
)
from papers.memoir.intervention.dataset import ExportLogger, UnifiedDataset
from papers.memoir.intervention.logger import InterventionLogger
from storage.controller_io import ControllerStorage

SCENARIOS = (
    ("nominal", "normal"), ("bursty_iot", "bursty_iot"),
    ("flashcrowd", "flash_crowd"), ("multi_service", "multi_service_congestion"),
    ("cloud_overload", "cloud_overload"),
)
TEASTORE = ("teastore-db", "teastore-registry", "teastore-auth", "teastore-image",
            "teastore-persistence", "teastore-recommender")


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temp.replace(path)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def schedule(rounds, seconds):
    from telemetry.schemas.config import load_experiments

    definitions = load_experiments().experiments
    result = []
    for round_number in range(1, rounds + 1):
        for experiment, source in SCENARIOS:
            scenario = definitions[source]
            result.append({
                "experiment": experiment, "episode_id": f"r{round_number:02d}_{experiment}",
                "round": round_number, "phase": "warmup", "source": f"experiments/{source}.yaml",
                "source_duration_seconds": scenario.duration_seconds,
                "duration_seconds": seconds, "workload_profile": scenario.workload_profile,
                "workload_params": scenario.workload_params, "requested_services": scenario.services,
                "actual_services": [s for s in scenario.services if s != "synthetic-network"],
                "network_profile": scenario.network_profile,
                "chaos": [a.model_dump() for a in scenario.chaos],
                "seed": 7100 + len(result),
            })
    return result


class JSONControllerStorage(ControllerStorage):
    """Keep manager lifecycle compatibility without creating auxiliary CSVs."""
    def __init__(self, root, dataset, context):
        self.base_dir = root
        self.controller_dir = root / "logs/controllers"
        self.controller_dir.mkdir(parents=True)
        self.state_path = self.controller_dir / "state.json"
        self.dataset, self.context = dataset, context
        self.actions = InterventionLogger(self.controller_dir / "actions.jsonl")
        self.errors = InterventionLogger(self.controller_dir / "validation_errors.jsonl")

    def append_action(self, row, dry_run=False):
        self.actions.write({**row, "dry_run": dry_run})
        self.dataset.append("decision", row, self.context())

    def append_validation_error(self, controller, message):
        self.errors.write({"controller": controller, "message": message, "timestamp": time.time()})

    def load_action_history(self, limit=50):
        return []

    def load_dry_run_history(self, limit=50):
        return []


class Conditions:
    def __init__(self, episode_id):
        self._lock = threading.Lock()
        self.value = {"episode_id": episode_id, "generation": 0, "verified": True,
                      "valid_since": time.time(), "network": "default", "stress": "off"}

    def update(self, **kwargs):
        with self._lock:
            self.value = {**self.value, **kwargs, "generation": self.value["generation"] + 1,
                          "valid_since": time.time()}

    def get(self):
        with self._lock:
            return copy.deepcopy(self.value)


class AnnotatedCollector:
    def __init__(self, collector, conditions):
        self.collector, self.conditions = collector, conditions

    async def collect(self):
        result = await self.collector.collect()
        result["experiment_conditions"] = self.conditions.get()
        return result


class FileTail:
    def __init__(self, path):
        self.path, self.offset = path, 0

    def read(self):
        if not self.path.exists():
            return []
        result = []
        with self.path.open() as stream:
            stream.seek(self.offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line or not line.endswith("\n"):
                    self.offset = start
                    break
                self.offset = stream.tell()
                result.append(json.loads(line))
        return result


class ReplicaLease:
    """CAS startup/restoration for existing TeaStore deployments, never templates."""
    def __init__(self, apps, namespace, events, journal):
        self.apps, self.namespace, self.events, self.journal = apps, namespace, events, journal
        self.owned = {}

    def start(self, name):
        d = self.apps.read_namespaced_deployment(name, self.namespace, _request_timeout=(3, 10))
        if d.spec.replicas != 0:
            return
        entry = {"uid": d.metadata.uid, "template": fingerprint(d), "before": 0, "last": 1}
        self.owned[name] = entry
        atomic_json(self.journal, self.owned)  # durable intent before mutation
        self.apps.patch_namespaced_deployment(name, self.namespace,
            {"metadata": {"resourceVersion": d.metadata.resource_version}, "spec": {"replicas": 1}},
            _request_timeout=(3, 10))
        self.events.write({"event": "teastore_startup", "name": name, **entry, "timestamp": time.time()})

    def restore(self):
        results = {}
        for name, entry in self.owned.items():
            try:
                d = self.apps.read_namespaced_deployment(name, self.namespace, _request_timeout=(3, 10))
                if d.metadata.uid != entry["uid"] or fingerprint(d) != entry["template"] or d.spec.replicas != entry["last"]:
                    results[name] = "external_change_preserved"
                    continue
                self.apps.patch_namespaced_deployment(name, self.namespace,
                    {"metadata": {"resourceVersion": d.metadata.resource_version}, "spec": {"replicas": entry["before"]}},
                    _request_timeout=(3, 10))
                results[name] = "restored"
            except Exception as exc:
                results[name] = f"restore_error: {exc}"
        return results


class ScopedChaos:
    """Only this run's explicit app-scoped CRDs can be deleted by the runner."""
    def __init__(self, api, namespace, run_id, events):
        self.api, self.namespace, self.run_id, self.events = api, namespace, run_id, events
        self.owned = {}

    async def create(self, suffix, kind, spec):
        plural = {"NetworkChaos": "networkchaos", "StressChaos": "stresschaos"}[kind]
        name = f"mop-{self.run_id[-8:]}-{suffix}"
        body = {"apiVersion": "chaos-mesh.org/v1alpha1", "kind": kind,
                "metadata": {"name": name, "namespace": self.namespace, "labels": {"memoir-study": self.run_id}},
                "spec": spec}
        self.events.write({"event": "chaos_requested", "timestamp": time.time(), "body": body})
        obj = await asyncio.to_thread(self.api.create_namespaced_custom_object,
            "chaos-mesh.org", "v1alpha1", self.namespace, plural, body, _request_timeout=(3, 15))
        self.owned[name] = (plural, obj["metadata"]["uid"])
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            obj = await asyncio.to_thread(self.api.get_namespaced_custom_object,
                "chaos-mesh.org", "v1alpha1", self.namespace, plural, name, _request_timeout=(3, 10))
            conditions = obj.get("status", {}).get("conditions", [])
            if any(c.get("type") == "AllInjected" and c.get("status") == "True" for c in conditions):
                self.events.write({"event": "chaos_injected", "timestamp": time.time(), "name": name, "status": obj.get("status")})
                return name
            await asyncio.sleep(2)
        self.events.write({"event": "chaos_unverified", "timestamp": time.time(), "name": name, "status": obj.get("status")})
        raise RuntimeError(f"Chaos injection not confirmed: {name}")

    async def clear(self):
        for name, (plural, uid) in list(self.owned.items()):
            obj = await asyncio.to_thread(self.api.get_namespaced_custom_object,
                "chaos-mesh.org", "v1alpha1", self.namespace, plural, name, _request_timeout=(3, 10))
            if obj["metadata"]["uid"] != uid or obj["metadata"].get("labels", {}).get("memoir-study") != self.run_id:
                raise RuntimeError("Chaos ownership changed; refusing deletion")
            await asyncio.to_thread(self.api.delete_namespaced_custom_object,
                "chaos-mesh.org", "v1alpha1", self.namespace, plural, name,
                body={"preconditions": {"uid": uid}}, _request_timeout=(3, 10))
            deadline = time.monotonic() + 45
            while True:
                try:
                    await asyncio.to_thread(self.api.get_namespaced_custom_object,
                        "chaos-mesh.org", "v1alpha1", self.namespace, plural, name, _request_timeout=(3, 10))
                except Exception as exc:
                    if getattr(exc, "status", None) == 404:
                        break
                    raise
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Chaos cleanup not confirmed: {name}")
                await asyncio.sleep(2)
            del self.owned[name]
            self.events.write({"event": "chaos_removed", "name": name, "timestamp": time.time()})


async def network_conditions(mesh, context, conditions, namespace):
    if context["network_profile"] != "edge_to_cloud":
        return
    conditions.update(verified=False, network="applying_edge_to_cloud")
    spec = {
        "action": "netem", "mode": "all", "duration": f"{int(context['duration_seconds'] + 180)}s",
        "selector": {"namespaces": [namespace], "labelSelectors": {"app": "frontend"}},
        "direction": "to", "target": {"mode": "all", "selector": {
            "namespaces": [namespace], "nodeSelectors": {"node-role": "cloud"},
            "expressionSelectors": [{"key": "app", "operator": "In", "values": ["productcatalogservice", "checkoutservice", "paymentservice"]}],
        }},
        "delay": {"latency": "20ms", "jitter": "5ms"}, "loss": {"loss": "0.1"},
    }
    # Chaos Mesh forbids combining bandwidth with netem. Record the unshaped
    # bandwidth explicitly rather than claiming the Helm profile's 500 Mbit/s.
    await mesh.create(context["episode_id"].replace("_", "-") + "-net", "NetworkChaos", spec)
    conditions.update(verified=True, network="edge_to_cloud_delay20ms_jitter5ms_loss0.1pct_bandwidth_unshaped")


async def stress_schedule(mesh, context, conditions, namespace, started):
    if not context["chaos"]:
        return
    action = context["chaos"][0]
    await asyncio.sleep(max(0, started + action["start_after"] - time.monotonic()))
    conditions.update(verified=False, stress="applying")
    spec = {"mode": "one", "duration": f"{action['duration']}s",
            "selector": {"namespaces": [namespace], "nodeSelectors": {"node-role": "cloud"},
                         "labelSelectors": {"app": "productcatalogservice"}},
            "stressors": {"cpu": {"workers": max(1, int(action["intensity"] / 10)), "load": int(action["intensity"])}}}
    try:
        await mesh.create(context["episode_id"].replace("_", "-") + "-cpu", "StressChaos", spec)
        conditions.update(verified=True, stress="productcatalogservice_cloud_container_cpu90pct")
        await asyncio.sleep(max(0, started + action["start_after"] + action["duration"] - time.monotonic()))
        conditions.update(verified=False, stress="recovering")
        await mesh.clear()
        conditions.update(verified=True, stress="off")
    except Exception as exc:
        conditions.update(verified=False, stress=f"injection_failed:{type(exc).__name__}")
        raise


async def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            await asyncio.to_thread(process.wait, 25)
        except subprocess.TimeoutExpired:
            process.kill()
            await asyncio.to_thread(process.wait)


async def restore_frontend(apps, namespace, initial, scope):
    current = await asyncio.to_thread(apps.read_namespaced_deployment, "frontend", namespace, _request_timeout=(3, 10))
    if current.metadata.uid != initial.metadata.uid or fingerprint(current) != fingerprint(initial) or current.spec.replicas != scope.last_count:
        raise RuntimeError("Frontend externally changed; restoration refused")
    if current.spec.replicas != initial.spec.replicas:
        await asyncio.to_thread(apps.patch_namespaced_deployment, "frontend", namespace,
            {"metadata": {"resourceVersion": current.metadata.resource_version}, "spec": {"replicas": initial.spec.replicas}},
            _request_timeout=(3, 10))
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        d = await asyncio.to_thread(apps.read_namespaced_deployment, "frontend", namespace, _request_timeout=(3, 10))
        if d.status.ready_replicas == initial.spec.replicas and d.status.available_replicas == initial.spec.replicas and d.status.updated_replicas == initial.spec.replicas:
            scope.last_count = initial.spec.replicas
            return
        await asyncio.sleep(2)
    raise TimeoutError("Frontend restoration not ready")


async def run_episode(context, args, dataset, apps, api, initial, agent_port, drain, heartbeat):
    from controllers.executor import KubernetesScalingExecutor
    from controllers.manager import ControllerManager
    from graph_builder.topology import GraphBuilder
    from papers.memoir.intervention.collection import OutcomeCollectionRunner, make_collector
    from storage.experiment_runtime import set_experiment_runtime
    from telemetry.schemas.config import load_workloads
    from traffic.generator import RealTrafficGenerator

    directory = args.output / "episodes" / context["episode_id"]
    directory.mkdir(parents=True)
    events = InterventionLogger(directory / "events.jsonl")
    conditions = Conditions(context["episode_id"])
    mesh = ScopedChaos(api, args.namespace, args.output.name, events)
    scope = ScopedReplicaClient(apps, args.namespace, initial, events, maximum=args.max_replicas)
    report = {**context, "status": "running", "started_at": time.time()}
    atomic_json(directory / "episode.json", report)
    runner = manager = traffic = traffic_task = stress_task = None
    failures = []
    get_context = lambda: copy.deepcopy(context)
    try:
        await network_conditions(mesh, context, conditions, args.namespace)
        runner = OutcomeCollectionRunner(directory / context["episode_id"],
            lambda: AnnotatedCollector(make_collector(namespace=args.namespace, endpoint_service="frontend",
                sla_threshold_ms=args.sla_ms, prometheus_service=args.prometheus_service,
                window_seconds=15, traffic_service="online-boutique"), conditions),
            interval_seconds=5, raw_requests=True)
        for attribute, kind in (("observations", "observation"), ("trials", "outcome")):
            setattr(runner.recorder, attribute, ExportLogger(getattr(runner.recorder, attribute), dataset, kind, get_context))
        workload = load_workloads().model_copy(deep=True)
        workload.services["online_boutique"]["endpoints"] = [
            {"path": "/", "weight": 55}, {"path": "/product/OLJCESPC7Z", "weight": 25}, {"path": "/cart", "weight": 20},
        ]
        random.seed(context["seed"])
        traffic = RealTrafficGenerator(workload)
        started = time.monotonic()
        stress_task = asyncio.create_task(stress_schedule(mesh, context, conditions, args.namespace, started))
        traffic_task = asyncio.create_task(traffic.run_profile(context["workload_profile"], context["workload_params"],
            duration=args.seconds + 100, services=context["actual_services"]))
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            measurement = runner.latest.get("endpoint_measurement") or {}
            if measurement.get("sample_count", 0) >= 20:
                break
            if traffic_task.done():
                raise RuntimeError(f"Traffic failed during warmup: {traffic_task.result()}")
            await asyncio.sleep(1)
        else:
            raise TimeoutError("Endpoint measurement not available during warmup")
        adapters = SnapshotAdapters(runner, args.namespace)
        manager = ControllerManager(storage=JSONControllerStorage(directory / "manager", dataset, get_context),
            workload_inspector=adapters, executor=KubernetesScalingExecutor(scope),
            observation_encoder=SimpleNamespace(build_graph=GraphBuilder().build_from_telemetry))
        manager.selected_id, manager.experiment_id = "memoir", context["episode_id"]
        manager.configs["memoir"].update(endpoint_url=f"http://127.0.0.1:{agent_port}/act",
            target_namespace=args.namespace, target_services=["frontend"], target_workloads=[],
            min_replicas=1, max_replicas=args.max_replicas, observation_type="raw", scaling_policy="step",
            timeout_ms=10000, cooldown_seconds=60, mop_enabled=True, mop_collect_outcomes=True,
            mop_sla_threshold_ms=args.sla_ms)
        manager._collector, manager._mop_outcome_collector = adapters, runner
        manager.mode = "active"
        manager.safety.set_active_controller("memoir")
        manager._plugin = manager._build_plugin("memoir")
        set_experiment_runtime(context["episode_id"], "running", base_dir=manager.storage.base_dir)
        context["phase"] = "active"
        last_heartbeat = 0
        while time.monotonic() - started < args.seconds:
            if (args.output / "STOP").exists():
                raise asyncio.CancelledError("Stop file requested")
            if traffic_task.done():
                raise RuntimeError(f"Traffic stopped early: {traffic_task.result()}")
            if stress_task.done() and not stress_task.cancelled() and stress_task.exception():
                raise stress_task.exception()
            await asyncio.to_thread(peer_status, args.gui)
            try:
                # Inference uses its own server; keep real traffic workers running
                # while the unchanged synchronous adapter waits for its reply.
                await asyncio.to_thread(lambda: asyncio.run(manager._tick()))
            except Exception as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
                events.write({"event": "tick_error", "timestamp": time.time(), "error": failures[-1]})
                if len(failures) >= 5:
                    raise RuntimeError("Repeated controller failures") from exc
            drain()
            if time.monotonic() - last_heartbeat >= 30:
                heartbeat(context, runner, manager)
                last_heartbeat = time.monotonic()
            await asyncio.sleep(args.interval)
        manager.mode = "stopped"
        manager.safety.set_active_controller(None)
        context["phase"] = "outcome_tail"
        if stress_task:
            await stress_task
        # 15 s settling + full disjoint 15 s endpoint window + scrape margin.
        for _ in range(9):
            await asyncio.sleep(5)
            drain()
            heartbeat(context, runner, manager)
        report["status"] = "completed"
    except asyncio.CancelledError:
        report["status"] = "stopped"
        raise
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        if stress_task and not stress_task.done():
            stress_task.cancel()
            await asyncio.gather(stress_task, return_exceptions=True)
        if manager:
            await manager.stop()
        elif runner:
            runner.close()
        if runner:
            await asyncio.to_thread(runner._thread.join, 20)
            if runner._thread.is_alive():
                raise RuntimeError("Outcome collector did not stop; refusing next episode")
            report.update(qualified_outcomes=runner.recorder.eligible, excluded_outcomes=runner.recorder.excluded,
                          collection_errors=runner.errors, dropped_acknowledgements=runner.dropped)
        if traffic:
            traffic.stop()
        if traffic_task:
            report["traffic"] = await traffic_task
        conditions.update(verified=False, network="cleanup", stress="cleanup")
        await mesh.clear()
        await restore_frontend(apps, args.namespace, initial, scope)
        drain()
        report.update(finished_at=time.time(), tick_errors=failures, conditions=conditions.get(), frontend_restored=True)
        atomic_json(directory / "episode.json", report)
        dataset.append("episode_summary", report, context)
    return report


async def run(args):
    from kubernetes import client, config
    from papers.memoir.intervention.replica_predictor import read_trials, sample_from_trial, KINDS

    if args.rounds < 1 or args.seconds < 60 or args.interval < 5:
        raise ValueError("Positive rounds, >=60 s episodes and >=5 s decision interval required")
    args.output.mkdir(parents=True, exist_ok=False)
    lock = (args.output.parent / "mop_live_experiment.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.cancel)
    events = InterventionLogger(args.output / "events.jsonl")
    dataset = UnifiedDataset(args.output / "training.csv", args.output.name)
    episodes = schedule(args.rounds, args.seconds)
    contexts = {c["episode_id"]: c for c in episodes}
    current = episodes[0]
    start = time.time()
    state = {"status": "preparing", "pid": os.getpid(), "started_at": start,
             "started_at_utc": datetime.fromtimestamp(start, timezone.utc).isoformat(),
             "planned_active_seconds": len(episodes) * args.seconds,
             "estimated_finish_utc": datetime.fromtimestamp(start + len(episodes) * (args.seconds + 60) + 180, timezone.utc).isoformat(),
             "dataset": str(dataset.path.resolve()), "episodes_completed": 0,
             "episodes_total": len(episodes), "controller": "original_MEMOIR", "mop_mode": "shadow"}
    atomic_json(args.output / "status.json", state)
    atomic_json(args.output / "schedule.json", episodes)
    process = None
    forwards = []
    lease = None
    reports = []
    tails = []
    source_hashes = {}
    try:
        state["original_manager"] = await asyncio.to_thread(peer_status, args.gui)
        config.load_kube_config()
        kube = client.ApiClient()
        apps, core, api = client.AppsV1Api(kube), client.CoreV1Api(kube), client.CustomObjectsApi(kube)
        if (await asyncio.to_thread(client.AutoscalingV2Api(kube).list_namespaced_horizontal_pod_autoscaler, args.namespace)).items:
            raise RuntimeError("HPA present; competing autoscalers refused")
        initial = await asyncio.to_thread(apps.read_namespaced_deployment, "frontend", args.namespace)
        if initial.spec.replicas != 1 or initial.status.ready_replicas != 1:
            raise RuntimeError("Expected one ready starting frontend replica")
        atomic_json(args.output / "initial_frontend.json", initial.to_dict())
        agent_data = args.output / "agent_data"
        agent_data.mkdir()
        for filename in ("checkpoint.pt", "memory.json"):
            source = args.agent_data / filename
            if source.exists():
                source_hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
                shutil.copy2(source, agent_data / filename)
        if not (agent_data / "checkpoint.pt").exists():
            raise RuntimeError("A trained original MEMOIR checkpoint is required")
        lease = ReplicaLease(apps, args.namespace, events, args.output / "teastore_lease.json")
        for name in TEASTORE:
            await asyncio.to_thread(lease.start, name)
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            deps = await asyncio.to_thread(apps.list_namespaced_deployment, args.namespace)
            ready_names = {d.metadata.name for d in deps.items if (d.status.ready_replicas or 0) >= 1}
            if set(TEASTORE) <= ready_names:
                break
            atomic_json(args.output / "status.json", {**state, "waiting_for_teastore": sorted(set(TEASTORE) - ready_names), "heartbeat": time.time()})
            await asyncio.sleep(5)
        else:
            raise TimeoutError("TeaStore dependencies not ready after six minutes")
        # Own dynamic loopback forwards; never restart someone else's tunnels.
        for service, target_port, env_key in (("frontend", 8080, "CEB_TRAFFIC_BOUTIQUE_URL"), ("teastore-recommender", 8080, "CEB_TRAFFIC_TEASTORE_URL")):
            local = free_port()
            log = (args.output / f"{service}_forward.log").open("w")
            forward = subprocess.Popen(["kubectl", "-n", args.namespace, "port-forward", "--address", "127.0.0.1", f"service/{service}", f"{local}:{target_port}"], stdout=log, stderr=subprocess.STDOUT)
            forwards.append((forward, log))
            os.environ[env_key] = f"http://127.0.0.1:{local}"
            async with httpx.AsyncClient(timeout=5) as session:
                for _ in range(30):
                    try:
                        response = await session.get(os.environ[env_key] + "/")
                        if response.status_code < 400:
                            break
                    except httpx.HTTPError:
                        pass
                    if forward.poll() is not None:
                        raise RuntimeError(f"Port forward failed: {service}")
                    await asyncio.sleep(1)
                else:
                    raise TimeoutError(f"Workload endpoint unavailable: {service}")
        os.environ["CEB_TRAFFIC_MODE"] = "local"
        agent_port = free_port()
        env = {**os.environ, "CEB_MEMOIR_DATA": str(agent_data), "CEB_MEMOIR_LIVE_DIR": str(args.output / "live"),
               "CEB_MEMOIR_LIVE_STEP_FORMAT": "jsonl", "CEB_MEMOIR_MOP_ENABLED": "true", "CEB_MEMOIR_MOP_MODE": "shadow",
               "CEB_MEMOIR_MOP_ROUTER": "deterministic", "CEB_MEMOIR_MOP_TOP_K": "2", "CEB_LLM_MODEL": args.llm_model,
               "CEB_LLM_BASE_URL": "http://127.0.0.1:11434", "CEB_AGENT_DEVICE": "cpu", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        # No inherited predictor may silently change the study conditions.
        env.pop("CEB_MEMOIR_MOP_REPLICA_MODEL", None)
        agent_log = (args.output / "agent.log").open("w")
        process = subprocess.Popen([sys.executable, "-u", "-m", "uvicorn", "papers.memoir.server:app", "--host", "127.0.0.1", "--port", str(agent_port)], env=env, stdout=agent_log, stderr=subprocess.STDOUT)
        state.update(agent_port=agent_port, agent_pid=process.pid)
        state["initial_agent_health"] = await wait_agent(agent_port, process)
        tails = [(FileTail(args.output / "live/live_step_metrics.jsonl"), "agent_step"),
                 (FileTail(args.output / "live/live_llm_guidance.jsonl"), "guidance"),
                 (FileTail(agent_data / "mop/decisions.jsonl"), "shadow_decision")]

        def drain():
            for tail, kind in tails:
                for record in tail.read():
                    context = contexts.get(record.get("experiment_id"), current)
                    dataset.append(kind, record, context)

        def heartbeat(context, runner, manager):
            state.update(status="running", heartbeat=time.time(), current_episode=context["episode_id"],
                         current_experiment=context["experiment"], current_phase=context["phase"],
                         collection_errors=runner.errors, dropped_acknowledgements=runner.dropped,
                         last_action=manager.monitor.get("last_action"), frontend_replicas=manager.monitor.get("new_replicas"),
                         **dataset.stats())
            atomic_json(args.output / "status.json", state)
            print(json.dumps({k: state[k] for k in ("status", "current_episode", "current_phase", "episodes_completed", "qualified_outcomes", "last_action", "frontend_replicas")}), flush=True)

        for context in episodes:
            current = context
            if time.time() - start > args.max_wall_seconds:
                raise TimeoutError("Study wall-time bound reached")
            state.update(status="running", current_episode=context["episode_id"], current_experiment=context["experiment"], current_phase="warmup", heartbeat=time.time())
            atomic_json(args.output / "status.json", state)
            report = await run_episode(context, args, dataset, apps, api, initial, agent_port, drain, heartbeat)
            reports.append(report)
            state["episodes_completed"] = len(reports)
            atomic_json(args.output / "episodes.json", reports)
            if process.poll() is not None or any(p.poll() is not None for p, _ in forwards):
                raise RuntimeError("Owned agent/forward exited; refusing invalid collection")
        state["status"] = "completed"
        async with httpx.AsyncClient(timeout=5) as session:
            state["final_agent_health"] = (await session.get(f"http://127.0.0.1:{agent_port}/health")).json()
    except asyncio.CancelledError:
        state["status"] = "stopped"
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        events.write({"event": "study_failed", "timestamp": time.time(), "error": state["error"]})
        raise
    finally:
        await stop_process(process)
        for process_, log in forwards:
            await stop_process(process_)
            log.close()
        if lease:
            state["teastore_cleanup"] = await asyncio.to_thread(lease.restore)
        state["source_files_unchanged"] = all(Path(p).exists() and hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in source_hashes.items())
        state.update(finished_at=time.time(), **dataset.stats())
        dataset.close()
        # Revalidate labels from the CSV itself. This is a readiness audit only;
        # no predictor is trained or installed by the collection process.
        from collections import Counter
        actions, reasons = Counter(), Counter()
        for trial in read_trials(dataset.path):
            row, reason = sample_from_trial(trial)
            if row:
                actions[row["kind"]] += 1
            else:
                reasons[reason] += 1
        state["training_readiness"] = {"verified_samples": sum(actions.values()), "action_counts": dict(actions),
            "minimum_total_samples": 240, "missing_actions": [k for k in KINDS if not actions[k]],
            "exclusions": dict(reasons), "model_trained": False,
            "note": "Sample count alone is insufficient: chronological splits, action support and held-out validation are still required."}
        atomic_json(args.output / "status.json", state)
        atomic_json(args.output / "summary.json", state)
        print(json.dumps(state, default=str), flush=True)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--max-wall-seconds", type=int, default=10500)
    parser.add_argument("--namespace", default="cloud-edge-bench")
    parser.add_argument("--max-replicas", type=int, default=8)
    parser.add_argument("--agent-data", type=Path, default=Path("storage/logs/agents/memoir"))
    parser.add_argument("--gui", default="http://127.0.0.1:8501")
    parser.add_argument("--llm-model", default="qwen3:4b")
    parser.add_argument("--sla-ms", type=float, default=200)
    parser.add_argument("--prometheus-service", default="cloud-edge-bench-kube-prom-prometheus:9090")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
