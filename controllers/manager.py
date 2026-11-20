"""Controller lifecycle orchestration."""

from __future__ import annotations

import asyncio
import copy
import os
import time
import json
import uuid
from collections import deque
from datetime import UTC, datetime
from typing import Any

from common.logging import get_logger
from controllers.adapters.external_http import ExternalHTTPControllerAdapter
from controllers.adapters.hpa import HPAControllerAdapter
from controllers.adapters.random import RandomControllerAdapter
from controllers.adapters.threshold import ThresholdControllerAdapter
from controllers.adapters.vpa import VPAControllerAdapter
from controllers.base import ControllerPlugin
from controllers.catalog import CONTROLLER_CATALOG, get_controller
from controllers.encoding import ObservationEncoder
from controllers.executor import KubernetesScalingExecutor
from controllers.safety import SafetyValidator, resolve_replicas
from controllers.scaling import (
    desired_replicas_from_utilization,
    resolve_utilization_scaling,
    service_util_pct,
)
from controllers.targets import resolve_target_services, service_load_summary
from controllers.workloads import list_workload_catalog, normalize_workload_ids
from controllers.types import ActionRecord, ControllerAction, Observation
from storage.controller_io import ControllerStorage
from storage.experiment_runtime import read_experiment_runtime
from storage.metrics import (
    build_node_utilization,
    compute_success_rate,
    compute_latency,
    summarize_cluster_utilization,
)
from external_agents.dqn.reward import reward_from_observation
from telemetry.collectors.collector import TelemetryCollector
from telemetry.collectors.workload_view import ClusterWorkloadInspector

logger = get_logger(__name__)

LEGACY_CONTROLLER_IDS = {"dqn": "dueling_ddqn", "ddqn": "dueling_ddqn"}


class ControllerManager:
    """Select, connect, configure, and run scaling controllers."""

    def __init__(
        self,
        storage: ControllerStorage | None = None,
        workload_inspector: ClusterWorkloadInspector | None = None,
        executor: KubernetesScalingExecutor | None = None,
        observation_encoder: ObservationEncoder | None = None,
    ) -> None:
        self.storage = storage or ControllerStorage()
        self.workload_inspector = workload_inspector or ClusterWorkloadInspector(namespace="cloud-edge-bench")
        self.executor = executor or KubernetesScalingExecutor()
        self.safety = SafetyValidator()
        self._collector = TelemetryCollector()
        self._observation_encoder = observation_encoder
        self._loop_task: asyncio.Task[None] | None = None
        self._plugin: ControllerPlugin | None = None

        persisted = self._migrate_persisted_state(self.storage.load_state())
        self.selected_id: str = persisted.get("selected_id", "hpa")
        self.configs: dict[str, dict[str, Any]] = persisted.get("configs") or self._default_configs()
        self.mode: str = persisted.get("mode", "stopped")
        self.status_by_id: dict[str, str] = persisted.get("status_by_id") or {}
        self.last_decision_time: float | None = persisted.get("last_decision_time")
        self.validation_errors: list[str] = persisted.get("validation_errors") or []
        self.monitor: dict[str, Any] = persisted.get("monitor") or self._empty_monitor()
        self.experiment_id: str = persisted.get("experiment_id", "exp_001")
        self._last_resolved_services: list[str] = persisted.get("last_resolved_services") or []
        self._last_resolved_workloads: list[str] = persisted.get("last_resolved_workloads") or []

        for item in CONTROLLER_CATALOG:
            self.status_by_id.setdefault(item.id, "available")

    def _get_observation_encoder(self) -> ObservationEncoder:
        if self._observation_encoder is None:
            self._observation_encoder = ObservationEncoder()
        return self._observation_encoder

    @staticmethod
    def _migrate_persisted_state(persisted: dict[str, Any]) -> dict[str, Any]:
        migrated = copy.deepcopy(persisted)
        selected = migrated.get("selected_id", "hpa")
        if selected in LEGACY_CONTROLLER_IDS:
            migrated["selected_id"] = LEGACY_CONTROLLER_IDS[selected]

        configs = dict(migrated.get("configs") or {})
        for old_id, new_id in LEGACY_CONTROLLER_IDS.items():
            if old_id not in configs:
                continue
            legacy = configs.pop(old_id)
            merged = configs.get(new_id, {})
            if not merged:
                configs[new_id] = legacy
            elif legacy.get("endpoint_url") and not merged.get("endpoint_url"):
                configs[new_id] = {**merged, **legacy}
        migrated["configs"] = configs

        status_by_id = dict(migrated.get("status_by_id") or {})
        for old_id, new_id in LEGACY_CONTROLLER_IDS.items():
            if old_id in status_by_id and new_id not in status_by_id:
                status_by_id[new_id] = status_by_id.pop(old_id)
            else:
                status_by_id.pop(old_id, None)
        migrated["status_by_id"] = status_by_id
        return migrated

    def _default_configs(self) -> dict[str, dict[str, Any]]:
        return {item.id: copy.deepcopy(item.default_config) for item in CONTROLLER_CATALOG}

    def _empty_monitor(self) -> dict[str, Any]:
        return {
            "active_controller": None,
            "mode": "stopped",
            "last_observation_timestamp": None,
            "last_action": None,
            "target_service": None,
            "previous_replicas": None,
            "new_replicas": None,
            "action_accepted": None,
            "rejection_reason": None,
            "controller_latency_ms": None,
            "encoder_latency_ms": None,
            "embedding_dim": None,
            "reward_preview": None,
            "sla_status": "healthy",
        }

    def _persist(self) -> None:
        self.storage.save_state(
            {
                "selected_id": self.selected_id,
                "configs": self.configs,
                "mode": self.mode,
                "status_by_id": self.status_by_id,
                "last_decision_time": self.last_decision_time,
                "validation_errors": self.validation_errors[-20:],
                "monitor": self.monitor,
                "experiment_id": self.experiment_id,
                "last_resolved_services": self._last_resolved_services,
                "last_resolved_workloads": self._last_resolved_workloads,
            }
        )

    def list_controllers(self) -> list[dict[str, Any]]:
        cards = []
        for item in CONTROLLER_CATALOG:
            status = self.status_by_id.get(item.id, "available")
            if self.selected_id == item.id and self.mode in {"active", "dry-run"}:
                status = "running"
            cards.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "kind": item.kind,
                    "status": status,
                    "supported_actions": item.supported_actions,
                    "observation_input": item.observation_input,
                    "last_decision_time": self.last_decision_time if item.id == self.selected_id else None,
                    "selected": item.id == self.selected_id,
                    "active": item.id == self.selected_id and self.mode != "stopped",
                }
            )
        return cards

    def get_config(self, controller_id: str | None = None) -> dict[str, Any]:
        cid = controller_id or self.selected_id
        return copy.deepcopy(self.configs.get(cid, {}))

    def set_config(self, controller_id: str, config: dict[str, Any]) -> dict[str, Any]:
        if get_controller(controller_id) is None:
            raise ValueError(f"Unknown controller: {controller_id}")
        merged = {**self.configs.get(controller_id, {}), **config}
        collection_keys = {"mop_enabled", "mop_collect_outcomes", "mop_endpoint_service", "mop_traffic_service",
                           "mop_sla_threshold_ms", "mop_prometheus_service", "mop_prometheus_url",
                           "mop_measurement_window_seconds", "mop_collection_interval_seconds"}
        if controller_id == "memoir" and collection_keys.intersection(config) and getattr(self, "_mop_outcome_collector", None) is not None:
            self._mop_outcome_collector.close()
            self._mop_outcome_collector = None
        self.configs[controller_id] = merged
        self._persist()
        return merged

    def select(self, controller_id: str) -> None:
        if get_controller(controller_id) is None:
            raise ValueError(f"Unknown controller: {controller_id}")
        if self.mode != "stopped":
            raise RuntimeError("Stop the active controller before switching")
        self.selected_id = controller_id
        self._persist()

    def _build_plugin(self, controller_id: str) -> ControllerPlugin:
        definition = get_controller(controller_id)
        if definition is None:
            raise ValueError(f"Unknown controller: {controller_id}")
        config = self.configs.get(controller_id, definition.default_config)
        adapter = definition.adapter
        if adapter == "hpa":
            return HPAControllerAdapter(config)
        if adapter == "vpa":
            return VPAControllerAdapter(config)
        if adapter == "external_http":
            return ExternalHTTPControllerAdapter(config)
        if adapter == "random":
            return RandomControllerAdapter(config)
        if adapter == "threshold":
            return ThresholdControllerAdapter(config)
        return ExternalHTTPControllerAdapter(config)

    def connect(self, controller_id: str | None = None) -> dict[str, Any]:
        cid = controller_id or self.selected_id
        plugin = self._build_plugin(cid)
        ok = plugin.connect()
        health = plugin.health()
        self.status_by_id[cid] = health.status if ok else "disconnected"
        if not ok:
            self.status_by_id[cid] = "failed" if health.status == "failed" else "disconnected"
        elif cid == self.selected_id:
            self._plugin = plugin
        self._persist()
        return {"connected": ok, "status": self.status_by_id[cid], "message": health.message, "latency_ms": health.latency_ms}

    def validate(self, controller_id: str | None = None) -> dict[str, Any]:
        cid = controller_id or self.selected_id
        definition = get_controller(cid)
        if definition is None:
            return {"valid": False, "errors": ["Unknown controller"]}
        config = self.configs.get(cid, {})
        errors: list[str] = []
        obs_type = str(config.get("observation_type", definition.observation_input.split()[0]))
        if obs_type not in {"raw", "graph", "embedding"}:
            errors.append(f"Unsupported observation_type: {obs_type}")
        action_type = str(config.get("action_type", "scaling"))
        if action_type != "scaling":
            errors.append(f"Unsupported action_type: {action_type}")
        if definition.adapter == "external_http" and not config.get("endpoint_url"):
            errors.append("endpoint_url is required for external controllers")
        min_r = int(config.get("min_replicas", 1))
        max_r = int(config.get("max_replicas", 10))
        if min_r > max_r:
            errors.append("min_replicas cannot exceed max_replicas")
        scaling_policy = str(config.get("scaling_policy", "step"))
        if scaling_policy not in {"step", "utilization"}:
            errors.append(f"Unsupported scaling_policy: {scaling_policy}")
        target_util = float(config.get("target_cpu_util_pct", 70))
        if scaling_policy == "utilization" and not (1 <= target_util <= 100):
            errors.append("target_cpu_util_pct must be between 1 and 100")
        if errors:
            self.validation_errors.extend(errors)
            for err in errors:
                self.storage.append_validation_error(cid, err)
        self._persist()
        return {"valid": not errors, "errors": errors}

    async def start(self, dry_run: bool = False) -> dict[str, Any]:
        if self.mode != "stopped" and not dry_run:
            return {"ok": False, "message": "Controller already running"}
        if dry_run and self.mode == "active":
            return {"ok": False, "message": "Stop active controller before dry-run"}

        validation = self.validate()
        if not validation["valid"]:
            return {"ok": False, "message": "; ".join(validation["errors"])}

        connect_result = self.connect()
        if not connect_result["connected"]:
            return {"ok": False, "message": connect_result.get("message", "Connect failed")}

        self._plugin = self._build_plugin(self.selected_id)
        self.mode = "dry-run" if dry_run else "active"
        self.safety.set_active_controller(self.selected_id)
        self.status_by_id[self.selected_id] = "running"
        self.monitor["active_controller"] = get_controller(self.selected_id).name if get_controller(self.selected_id) else self.selected_id
        self.monitor["mode"] = self.mode
        self._persist()

        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._decision_loop())

        return {"ok": True, "mode": self.mode}

    async def stop(self) -> dict[str, Any]:
        self.mode = "stopped"
        if getattr(self, "_mop_outcome_collector", None) is not None:
            self._mop_outcome_collector.close()
            self._mop_outcome_collector = None
        self.status_by_id[self.selected_id] = "connected"
        self.monitor["mode"] = "stopped"
        self.safety.set_active_controller(None)
        if self._plugin:
            self._plugin.shutdown()
        self._persist()
        return {"ok": True, "mode": "stopped"}

    def reset(self) -> dict[str, Any]:
        self.mode = "stopped"
        if getattr(self, "_mop_outcome_collector", None) is not None:
            self._mop_outcome_collector.close()
            self._mop_outcome_collector = None
        self.safety.reset()
        self.validation_errors.clear()
        self.monitor = self._empty_monitor()
        self.last_decision_time = None
        for item in CONTROLLER_CATALOG:
            if self.status_by_id.get(item.id) == "running":
                self.status_by_id[item.id] = "available"
        if self._plugin:
            self._plugin.shutdown()
            self._plugin = None
        self._persist()
        return {"ok": True}

    async def _decision_loop(self) -> None:
        while self.mode in {"active", "dry-run"}:
            try:
                await self._tick()
            except Exception as exc:  # noqa: BLE001
                logger.error("controller_tick_failed", error=str(exc))
                self.status_by_id[self.selected_id] = "failed"
            config = self.configs.get(self.selected_id, {})
            interval = float(config.get("decision_interval_seconds", 10))
            await asyncio.sleep(interval)

    async def _tick(self) -> None:
        if self._plugin is None:
            self._plugin = self._build_plugin(self.selected_id)

        config = self.configs.get(self.selected_id, {})
        workloads = await self.workload_inspector.get_workload_snapshot()
        telemetry = await self._collector.collect_all()
        app_metrics = telemetry.get("application_metrics", {})
        network_metrics = telemetry.get("network_metrics", {})
        success = compute_success_rate(app_metrics, workloads)
        latency_now = compute_latency(app_metrics, network_metrics)

        observation = await self._build_observation(
            config, workloads, app_metrics, success, latency_now, telemetry
        )
        self._last_resolved_services = list(observation.action_space.get("target_services") or [])
        self._last_resolved_workloads = list(observation.action_space.get("target_workloads") or [])
        start = time.perf_counter()
        action = self._plugin.act(observation)
        latency_ms = (time.perf_counter() - start) * 1000

        namespace = str(config.get("target_namespace", "cloud-edge-bench"))
        current = self.executor.get_replicas(namespace, action.target_service)
        min_r = int(config.get("min_replicas", 1))
        max_r = int(config.get("max_replicas", 10))
        scaling_policy = str(config.get("scaling_policy", "step"))

        if scaling_policy == "utilization":
            util_pct = service_util_pct(observation.observation, action.target_service)
            target_util = float(config.get("target_cpu_util_pct", 70))
            new_replicas, effective_action = resolve_utilization_scaling(
                action,
                current,
                util_pct,
                target_util,
                min_r,
                max_r,
            )
            if effective_action == "set_replicas":
                action = ControllerAction(
                    action="set_replicas",
                    target_service=action.target_service,
                    replicas=new_replicas,
                    confidence=action.confidence,
                    metadata={
                        **action.metadata,
                        "scaling_policy": "utilization",
                        "util_pct": round(util_pct, 2),
                        "target_util_pct": target_util,
                        "desired_from_util": new_replicas,
                    },
                )
            else:
                new_replicas = current
                action = ControllerAction(
                    action="maintain",
                    target_service=action.target_service,
                    confidence=action.confidence,
                    metadata={
                        **action.metadata,
                        "scaling_policy": "utilization",
                        "util_pct": round(util_pct, 2),
                        "target_util_pct": target_util,
                        "desired_from_util": desired_replicas_from_utilization(
                            current, util_pct, target_util, min_r, max_r
                        ),
                    },
                )
        else:
            new_replicas = resolve_replicas(action, current, min_r, max_r)

        validation = self.safety.validate(
            action,
            config,
            workloads,
            current,
            new_replicas,
            self.selected_id,
            self.mode,
        )

        dry_run = self.mode == "dry-run"
        accepted = validation.valid
        rejection = validation.reason if not validation.valid else ""

        exec_result = None
        if validation.valid:
            exec_result = self.executor.apply(
                namespace,
                action,
                new_replicas,
                get_controller(self.selected_id).name if get_controller(self.selected_id) else self.selected_id,
                dry_run=dry_run,
            )
            accepted = exec_result.accepted
            if exec_result.reason and not exec_result.accepted:
                rejection = exec_result.reason
            elif not dry_run and exec_result.accepted:
                # MEMOIR no-ops must not extend a scaling cooldown forever.
                # Keep the other adapters' existing bookkeeping unchanged.
                if self.selected_id != "memoir" or exec_result.new_replicas != exec_result.old_replicas:
                    self.safety.record_applied(action.target_service)

        reward_preview = self._reward_preview(observation.observation, action.action, accepted)

        ts = time.time()
        if self.selected_id == "memoir" and getattr(self, "_mop_outcome_collector", None) is not None:
            try:
                from papers.memoir.intervention.outcomes import ExecutionAcknowledgement

                try:
                    patch = json.loads(exec_result.k8s_response) if exec_result else {}
                except (TypeError, ValueError):
                    patch = {}
                self._mop_outcome_collector.acknowledge(ExecutionAcknowledgement(
                    execution_id=uuid.uuid4().hex, decision_id=uuid.uuid4().hex,
                    experiment_id=observation.experiment_id, timestamp=ts,
                    service=action.target_service, action=action.action,
                    replicas_before=exec_result.old_replicas if exec_result else current,
                    replicas_after=exec_result.new_replicas if exec_result else new_replicas,
                    accepted=bool(accepted and self.mode == "active"), dry_run=dry_run,
                    controller="memoir" if action.metadata.get("controller") == "memoir" else "unverified",
                    deployment_name=patch.get("deployment", action.target_service if action.action == "maintain" else None),
                    kubernetes_response=exec_result.k8s_response if exec_result else "",
                    decision_metadata=action.metadata,
                ), observation.observation.get("metadata", {}).get("mop", {}))
            except Exception as exc:
                logger.warning("mop_execution_record_failed", error=str(exc))
        if (self.selected_id == "memoir" and hasattr(self, "_mop_recent_interventions")
            and self.mode == "active" and accepted and new_replicas != current):
            self._mop_recent_interventions.append({
                "service": action.target_service,
                "kind": "replica_up" if new_replicas > current else "replica_down",
                "timestamp": ts, "executed": True,
            })
        context = self._action_context(ts, workloads, telemetry)
        self.last_decision_time = ts
        self.monitor.update(
            {
                "active_controller": get_controller(self.selected_id).name if get_controller(self.selected_id) else self.selected_id,
                "mode": self.mode,
                "last_observation_timestamp": observation.timestamp,
                "last_action": action.action,
                "target_service": action.target_service,
                "previous_replicas": current,
                "new_replicas": new_replicas,
                "action_accepted": accepted,
                "rejection_reason": rejection or None,
                "controller_latency_ms": round(latency_ms, 2),
                "encoder_latency_ms": observation.observation.get("metadata", {}).get("encoder_latency_ms"),
                "embedding_dim": observation.observation.get("metadata", {}).get("embedding_dim"),
                "reward_preview": reward_preview,
                "sla_status": success.get("sla_status", "healthy"),
            }
        )

        record = ActionRecord(
            timestamp=ts,
            controller=self.selected_id,
            service=action.target_service,
            observation_type=observation.observation_type,
            action=action.action,
            old_replicas=current,
            new_replicas=new_replicas,
            accepted=accepted,
            rejection_reason=rejection,
            latency_ms=round(latency_ms, 2),
            success_rate=float(success.get("success_pct", 100)),
            sla_status=str(success.get("sla_status", "healthy")),
            mode=self.mode,
            reward_preview=reward_preview,
            experiment_running=context["experiment_running"],
            experiment_id=context["experiment_id"],
            experiment_status=context["experiment_status"],
            cluster_cpu_avg_pct=context["cluster_cpu_avg_pct"],
            cluster_memory_avg_pct=context["cluster_memory_avg_pct"],
            cluster_network_avg_pct=context["cluster_network_avg_pct"],
            cluster_peak_util_pct=context["cluster_peak_util_pct"],
            node_count=context["node_count"],
            node_utilization_json=context["node_utilization_json"],
        )
        self.storage.append_action(record.to_row(), dry_run=dry_run)
        self._persist()

    def _action_context(
        self,
        timestamp: float,
        workloads: dict[str, Any],
        telemetry: dict[str, Any],
    ) -> dict[str, Any]:
        runtime = read_experiment_runtime(self.storage.base_dir)
        status = str(runtime.get("status", "idle"))
        experiment_id = str(runtime.get("experiment_id", ""))
        try:
            graph_dict = self._get_observation_encoder().build_graph(telemetry).to_dict()
        except Exception as exc:  # noqa: BLE001
            logger.warning("action_context_graph_failed", error=str(exc))
            graph_dict = {}

        node_rows = build_node_utilization(timestamp, workloads, graph_dict, telemetry)
        summary = summarize_cluster_utilization(node_rows)
        return {
            "experiment_running": status in {"running", "stopping"},
            "experiment_id": experiment_id,
            "experiment_status": status,
            **summary,
        }

    async def _build_observation(
        self,
        config: dict[str, Any],
        workloads: dict[str, Any],
        app_metrics: dict[str, float],
        success: dict[str, Any],
        latency_now: dict[str, Any],
        telemetry: dict[str, Any],
    ) -> Observation:
        runtime = read_experiment_runtime(self.storage.base_dir)
        experiment_id = str(runtime.get("experiment_id") or self.experiment_id)
        obs_type = str(config.get("observation_type", "embedding"))
        workload_ids = normalize_workload_ids([str(w) for w in (config.get("target_workloads") or []) if w])
        services = resolve_target_services(config, workloads)
        cluster_scope = not workload_ids and not bool(config.get("target_services"))
        service_rows = service_load_summary(workloads, service_filter=services if not cluster_scope else None)
        min_r = int(config.get("min_replicas", 1))
        max_r = int(config.get("max_replicas", 10))
        ts_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        sla = {
            "p95_latency_ms": float(latency_now.get("p95_ms", 0)),
            "success_rate": float(success.get("success_pct", 100)),
        }
        observation_body: dict[str, Any] = {
            "metadata": {
                "services": service_rows,
                "target_workloads": workload_ids,
                "target_services": services,
                "cluster_scope": cluster_scope,
                "cluster_nodes": len(workloads.get("cluster_nodes", [])),
                "service_count": len(service_rows),
                "sla": sla,
            },
        }
        try:
            graph_dict = self._get_observation_encoder().build_graph(telemetry).to_dict()
        except Exception:  # noqa: BLE001
            graph_dict = {}
        node_rows = build_node_utilization(time.time(), workloads, graph_dict, telemetry)
        observation_body["metadata"]["nodes"] = [
            {
                "name": row["node_name"],
                "cpu_capacity": 100.0,
                "cpu_used": row["cpu_utilization_pct"],
                "mem_capacity": 100.0,
                "mem_used": row["memory_utilization_pct"],
            }
            for row in node_rows
        ]
        if obs_type == "embedding":
            try:
                vector, enc_meta = self._get_observation_encoder().encode_embedding(telemetry)
                observation_body["embedding"] = vector
                observation_body["metadata"].update(enc_meta)
            except Exception as exc:  # noqa: BLE001
                logger.warning("graph_transformer_encode_failed", error=str(exc))
                observation_body["embedding"] = [
                    round(v, 4)
                    for v in self._simple_embedding(
                        workloads,
                        app_metrics,
                        target_dim=self._get_observation_encoder().embedding_dim,
                    )
                ]
                observation_body["metadata"].update(
                    {
                        "graph_id": f"graph_{int(time.time())}",
                        "embedding_dim": len(observation_body["embedding"]),
                        "encoder": "fallback_simple",
                        "encoder_error": str(exc),
                    }
                )
        elif obs_type == "graph":
            try:
                summary = self._get_observation_encoder().graph_summary(telemetry)
                observation_body.update(summary)
                observation_body["graph"] = self._get_observation_encoder().build_graph(telemetry).to_dict()
            except Exception as exc:  # noqa: BLE001
                logger.warning("graph_build_failed", error=str(exc))
                observation_body["graph_id"] = f"graph_{int(time.time())}"
                observation_body["nodes"] = len(workloads.get("services", []))
        else:
            observation_body["metrics"] = dict(list(app_metrics.items())[:20])

        # Additive, MEMOIR-only shadow metadata. All existing observations and
        # execution/safety contracts remain authoritative and unchanged.
        if self.selected_id == "memoir" and (
            config.get("mop_enabled", False)
            or os.environ.get("CEB_MEMOIR_MOP_ENABLED", "false").lower() in {"1", "true", "yes", "on"}
        ):
            try:
                from papers.memoir.intervention.telemetry import manager_metadata

                if not hasattr(self, "_mop_recent_interventions"):
                    self._mop_recent_interventions = deque(maxlen=128)
                collection_enabled = config.get("mop_collect_outcomes", False) or os.environ.get(
                    "CEB_MEMOIR_MOP_COLLECT", "false"
                ).lower() in {"1", "true", "yes", "on"}
                if collection_enabled and getattr(self, "_mop_outcome_collector", None) is None:
                    from papers.memoir.intervention.collection import start_for_manager

                    self._mop_outcome_collector = start_for_manager(config, self.storage.base_dir)
                collector = getattr(self, "_mop_outcome_collector", None)
                if collection_enabled and collector is not None:
                    collected = collector.latest
                    if collected and 0 <= time.time() - collected["observed_at"] <= 30:
                        # Keep MoP planning inside the manager's target scope.
                        scoped = {row["name"] for row in service_rows}
                        collected["services"] = [s for s in collected["services"] if s["name"] in scoped]
                        telemetry = {**telemetry, "mop": {**telemetry.get("mop", {}), **collected}}
                observation_body["metadata"]["mop"] = manager_metadata(
                    service_rows, telemetry, graph_dict,
                    sla_threshold_ms=config.get("mop_sla_threshold_ms"),
                    workload_source=workloads.get("source"),
                    metrics_source=workloads.get("metrics_source"),
                    latency_measurement=latency_now,
                )
                observation_body["metadata"]["mop"].setdefault(
                    "recent_interventions", list(self._mop_recent_interventions)
                )
            except Exception as exc:
                logger.warning("mop_metadata_failed", error=str(exc))

        return Observation(
            experiment_id=experiment_id,
            timestamp=ts_iso,
            observation_type=obs_type,
            observation=observation_body,
            action_space={
                "type": "scaling",
                "target_workloads": workload_ids,
                "target_services": services,
                "min_replicas": min_r,
                "max_replicas": max_r,
                "scaling_policy": str(config.get("scaling_policy", "step")),
                "target_cpu_util_pct": float(config.get("target_cpu_util_pct", 70)),
                "allowed_actions": ["scale_up", "scale_down", "maintain", "set_replicas"],
            },
        )

    def _simple_embedding(
        self,
        workloads: dict[str, Any],
        app_metrics: dict[str, float],
        target_dim: int = 32,
    ) -> list[float]:
        vals: list[float] = []
        cluster_nodes = workloads.get("cluster_nodes") or []
        if cluster_nodes:
            vals.append(len(cluster_nodes) / 10.0)

        services = workloads.get("services") or []
        running = [s for s in services if int(s.get("running_pods", 0) or 0) > 0]
        if running:
            cpu_avg = sum(float(s.get("avg_cpu_utilization_pct", 0) or 0) for s in running) / len(running)
            mem_avg = sum(float(s.get("avg_memory_utilization_pct", 0) or 0) for s in running) / len(running)
            pod_total = sum(int(s.get("running_pods", 0) or 0) for s in running)
            vals.extend([cpu_avg / 100.0, mem_avg / 100.0, pod_total / 100.0, len(running) / 50.0])

        for svc in sorted(running, key=lambda s: float(s.get("avg_cpu_utilization_pct", 0) or 0), reverse=True)[:8]:
            vals.extend(
                [
                    float(svc.get("avg_cpu_utilization_pct", 0) or 0) / 100.0,
                    float(svc.get("avg_memory_utilization_pct", 0) or 0) / 100.0,
                    float(svc.get("running_pods", 0) or 0) / 10.0,
                ]
            )

        for key in sorted(app_metrics.keys())[:8]:
            vals.append(min(1.0, float(app_metrics[key])))
        while len(vals) < target_dim:
            vals.append(0.0)
        return vals[:target_dim]

    def _reward_preview(self, observation: dict[str, Any], action_name: str, accepted: bool) -> float:
        action_idx = {"scale_down": 0, "maintain": 1, "scale_up": 2}.get(action_name, 1)
        reward = reward_from_observation(observation, action_idx)
        if not accepted:
            reward -= 0.2
        return round(reward, 3)

    def snapshot(self) -> dict[str, Any]:
        agent_training = self._agent_training_info()
        config = self.get_config()
        return {
            "controllers": self.list_controllers(),
            "selected_id": self.selected_id,
            "config": config,
            "workload_catalog": list_workload_catalog(),
            "resolved_target_services": self._last_resolved_services,
            "resolved_target_workloads": self._last_resolved_workloads,
            "mode": self.mode,
            "monitor": self.monitor,
            "validation_errors": self.validation_errors[-10:],
            "timeline": self.storage.load_timeline(30),
            "latency_history": [float(r.get("latency_ms", 0)) for r in self.storage.load_action_history(20)],
            "agent_training": agent_training,
        }

    def _agent_training_info(self) -> dict[str, Any] | None:
        definition = get_controller(self.selected_id)
        if definition is None or definition.adapter != "external_http":
            return None
        plugin = ExternalHTTPControllerAdapter(self.configs.get(self.selected_id, {}))
        return plugin.fetch_training_status()
