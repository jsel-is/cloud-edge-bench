"""One append-only CSV for live observations, decisions and verified outcomes.

Only outcome rows carry training labels. Full proof records in ``trial_json``
are revalidated by the replica trainer; CSV booleans alone never authorize a
label. Empty cells mean missing information, never measured zero.
"""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .logger import serializable


SERVICE_FIELDS = (
    "replicas", "cpu_usage_millicores", "cpu_request_millicores",
    "cpu_limit_millicores", "memory_usage_mib", "memory_request_mib",
    "memory_limit_mib", "cpu_throttled_ratio", "memory_pressure",
)
FIELDS = [
    "schema_version", "record_type", "timestamp", "wall_time_utc", "run_id",
    "experiment", "experiment_id", "episode_id", "round", "phase",
    "workload_profile", "workload_params_json", "requested_services_json",
    "actual_services_json", "network_profile", "experiment_conditions_json",
    "execution_id", "decision_id", "controller", "planner_identity", "service",
    "action", "accepted", "dry_run", "rejection_reason", "replicas_before",
    "replicas_after", "p95_before_ms", "p95_after_ms", "sla_threshold_ms",
    "endpoint_service", "before_request_rate_rps", "after_request_rate_rps",
    "before_sample_count", "after_sample_count", "before_failed_requests",
    "after_failed_requests", "before_window_start", "before_window_end",
    "after_window_start", "after_window_end", "measurement_source",
    "eligible_for_training", "success", "measured_outcome_kind",
    "exclusion_reasons_json", "prediction_error_ms", "predicted_p95_ms",
    "estimated_cost_cu", "cost_policy_json", "cost_is_estimate",
    "controller_latency_ms", "reward", "quality_z", "guidance_source",
    "guidance_json", "dreamer_ms", "faiss_ms", "total_decision_ms", "epsilon",
    "agent_steps", "selected_planners_json", "routing_json", "proposals_json",
    "arbitration_json", "planner_execution_ms_json", "routing_ms",
    "total_mop_ms", "predictor_version", "gate_version", "shadow_mode",
    "missing_telemetry_json", "services_json", "nodes_json", "dependencies_json",
    "network_latency_samples_json", "state_json", "trial_json", "raw_record_json",
    *[f"{when}_{field}" for when in ("before", "after") for field in SERVICE_FIELDS],
]


def compact(value):
    return json.dumps(serializable(value), allow_nan=False, separators=(",", ":"))


class UnifiedDataset:
    def __init__(self, path: Path, run_id: str):
        self.path, self.run_id = path, run_id
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("x", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._stream, fieldnames=FIELDS)
        self._writer.writeheader()
        self._stream.flush()
        self._lock = threading.Lock()
        self.counts, self.outcome_actions = Counter(), Counter()
        self.eligible = 0

    def append(self, kind: str, record: dict, context: dict):
        record = serializable(record)
        timestamp = record.get("timestamp", record.get("observed_at", time.time()))
        row = {
            "schema_version": "memoir-unified-dataset-v1", "record_type": kind,
            "timestamp": timestamp,
            "wall_time_utc": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
            "run_id": self.run_id, "experiment": context["experiment"],
            "experiment_id": context["episode_id"], "episode_id": context["episode_id"],
            "round": context["round"], "phase": context.get("phase", "active"),
            "workload_profile": context["workload_profile"],
            "workload_params_json": compact(context["workload_params"]),
            "requested_services_json": compact(context["requested_services"]),
            "actual_services_json": compact(context["actual_services"]),
            "network_profile": context["network_profile"],
            "controller": "memoir", "planner_identity": "dreamer", "shadow_mode": True,
        }
        if kind == "outcome":
            ack = record["execution"]
            row.update({k: ack.get(k) for k in (
                "execution_id", "decision_id", "controller", "service", "action",
                "accepted", "dry_run", "replicas_before", "replicas_after",
            )})
            row.update(
                timestamp=ack["timestamp"],
                wall_time_utc=datetime.fromtimestamp(ack["timestamp"], timezone.utc).isoformat(),
                eligible_for_training=record["eligible_for_training"], success=record.get("success"),
                measured_outcome_kind=record.get("measured_outcome_kind", "latency_window" if record["eligible_for_training"] else None),
                exclusion_reasons_json=compact(record["exclusion_reasons"]), trial_json=compact(record),
            )
            self._snapshot(row, record.get("before") or {}, "before", ack["service"])
            self._snapshot(row, record.get("after") or {}, "after", ack["service"])
            self._cost(row, record)
        elif kind == "observation":
            row["service"] = "frontend"
            self._snapshot(row, record, "before", "frontend")
            row["state_json"] = compact(record)
        elif kind == "decision":
            row.update({k: record.get(k) for k in (
                "service", "action", "accepted", "rejection_reason",
            )})
            row.update(replicas_before=record.get("old_replicas"), replicas_after=record.get("new_replicas"),
                       controller_latency_ms=record.get("latency_ms"), raw_record_json=compact(record))
        elif kind == "agent_step":
            row.update({k: record.get(k) for k in (
                "action", "reward", "quality_z", "guidance_source", "dreamer_ms",
                "faiss_ms", "total_decision_ms", "epsilon", "replicas_before", "replicas_after",
            )})
            row.update(service=record.get("target_service"), agent_steps=record.get("steps"),
                       raw_record_json=compact(record))
        elif kind == "guidance":
            row.update(guidance_source=record.get("source"), guidance_json=compact(record.get("guidance")),
                       raw_record_json=compact(record))
        elif kind == "shadow_decision":
            row.update(planner_identity="mixture", predictor_version=record.get("predictor_version"),
                       gate_version=record.get("gate_version"), routing_ms=record.get("routing_ms"),
                       total_mop_ms=record.get("total_mop_ms"))
            for source, target in (
                ("selected_planners", "selected_planners_json"), ("routing", "routing_json"),
                ("proposals", "proposals_json"), ("arbitration", "arbitration_json"),
                ("planner_execution_ms", "planner_execution_ms_json"),
            ):
                row[target] = compact(record.get(source))
            row["raw_record_json"] = compact(record)
        else:
            row["raw_record_json"] = compact(record)
        with self._lock:
            self._writer.writerow({k: "" if v is None else v for k, v in row.items()})
            self._stream.flush()
            self.counts[kind] += 1
            if kind == "outcome" and record["eligible_for_training"]:
                self.eligible += 1
                self.outcome_actions[record["execution"]["action"]] += 1

    @staticmethod
    def _snapshot(row, snapshot, when, service):
        svc = next((s for s in snapshot.get("services", []) if s["name"] == service), {})
        for field in SERVICE_FIELDS:
            row[f"{when}_{field}"] = svc.get(field)
        measurement = snapshot.get("endpoint_measurement") or {}
        row[f"p95_{when}_ms"] = measurement.get("p95_latency_ms")
        for key in ("sample_count", "failed_requests", "window_start", "window_end"):
            row[f"{when}_{key}"] = measurement.get(key)
        start, end = measurement.get("window_start"), measurement.get("window_end")
        if start is not None and end is not None and end > start:
            row[f"{when}_request_rate_rps"] = measurement["sample_count"] / (end - start)
        if when == "before":
            row.update(sla_threshold_ms=snapshot.get("sla_threshold_ms"),
                       endpoint_service=measurement.get("endpoint_service"), measurement_source=measurement.get("source"),
                       missing_telemetry_json=compact(snapshot.get("missing_telemetry")),
                       services_json=compact(snapshot.get("services")), nodes_json=compact(snapshot.get("nodes")),
                       dependencies_json=compact(snapshot.get("dependencies")),
                       network_latency_samples_json=compact(snapshot.get("network_latency_samples")),
                       experiment_conditions_json=compact(snapshot.get("experiment_conditions")))

    @staticmethod
    def _cost(row, trial):
        from .costs import CostConfig, estimate
        from .schema import DreamerDecision, Intervention
        from .telemetry import build_state

        ack = trial["execution"]
        kind = {"scale_up": "replica_up", "scale_down": "replica_down", "maintain": "maintain"}.get(ack["action"])
        if kind is None:
            return
        config = CostConfig()
        state = build_state(
            {"metadata": {"mop": trial["before"]}}, {}, timestamp=ack["timestamp"],
            experiment_id=ack["experiment_id"],
            dreamer=DreamerDecision(service=ack["service"], action_index={"scale_down": 0, "maintain": 1, "scale_up": 2}[ack["action"]], desired_replicas=ack["replicas_after"]),
        )
        row.update(estimated_cost_cu=estimate(Intervention(kind, ack["service"], 0 if kind == "maintain" else 1), state, config).total_cu,
                   cost_policy_json=compact(asdict(config)), cost_is_estimate=True)

    def stats(self):
        with self._lock:
            return {"rows": dict(self.counts), "qualified_outcomes": self.eligible,
                    "qualified_actions": dict(self.outcome_actions)}

    def close(self):
        with self._lock:
            self._stream.flush()
            os.fsync(self._stream.fileno())
            self._stream.close()


class ExportLogger:
    """Tee the existing verified audit stream into the single study CSV."""
    def __init__(self, original, dataset, kind, context):
        self.original, self.dataset, self.kind, self.context = original, dataset, kind, context

    def write(self, record):
        self.original.write(record)
        self.dataset.append(self.kind, record, self.context())
