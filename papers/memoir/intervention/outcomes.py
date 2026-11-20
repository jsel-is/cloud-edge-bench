"""Execution-bound observational baseline trials; shadow proposals are never labels."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .logger import InterventionLogger
from .schema import number


@dataclass(frozen=True)
class ExecutionAcknowledgement:
    execution_id: str
    decision_id: str
    experiment_id: str
    timestamp: float
    service: str
    action: str
    replicas_before: int
    replicas_after: int
    accepted: bool
    dry_run: bool
    controller: str
    deployment_name: str | None
    kubernetes_response: str
    decision_metadata: dict = field(default_factory=dict)


def deployment(snapshot: dict, name: str | None) -> dict | None:
    return next((d for d in snapshot.get("deployments", []) if d["name"] == name), None)


def ready(dep: dict | None, replicas: int) -> bool:
    return bool(
        dep
        and dep.get("uid")
        and replicas >= 1
        and number(dep.get("generation")) is not None
        and number(dep.get("observed_generation")) is not None
        and dep["observed_generation"] >= dep["generation"]
        and all(
            dep.get(k) == replicas
            for k in (
                "desired_replicas",
                "ready_replicas",
                "updated_replicas",
                "available_replicas",
            )
        )
    )


def measured_endpoint(
    snapshot: dict,
    *,
    not_before: float | None = None,
    allow_request_failures: bool = False,
) -> dict | None:
    value = snapshot.get("endpoint_measurement")
    if not isinstance(value, dict) or value.get("source") not in {
        "prometheus_endpoint_histogram",
        "traffic_generator_requests",
    }:
        return None
    failed = number(value.get("failed_requests"))
    failed_window = (
        value["source"] == "traffic_generator_requests"
        and failed is not None
        and failed > 0
    )
    if value["source"] == "traffic_generator_requests" and failed is None:
        return None
    if failed_window and not allow_request_failures:
        return None
    latency_key = "attempt_duration_p95_ms" if failed_window else "p95_latency_ms"
    for key in (latency_key, "window_start", "window_end", "sample_count"):
        if number(value.get(key)) is None:
            return None
    if (
        not value.get("measurement_id")
        or not value.get("endpoint_service")
        or value["sample_count"] < 20
        or value["window_end"] <= value["window_start"]
        or number(snapshot.get("observed_at")) is None
        or not 0 <= snapshot["observed_at"] - value["window_end"] <= 30
        or (not_before is not None and value["window_start"] < not_before)
        or (
            not_before is not None
            and value.get("earliest_request_start", value["window_start"]) < not_before
        )
    ):
        return None
    return value


def conditions_verified(before: dict, after: dict) -> bool:
    """Optional experiment provenance: never label across perturbation changes.

    Older collectors have no condition annotations and keep their existing
    contract. An annotated collector must provide matching, verified generations
    and measurement windows wholly within that condition generation.
    """
    if "experiment_conditions" not in before and "experiment_conditions" not in after:
        return True
    old, new = before.get("experiment_conditions"), after.get("experiment_conditions")
    if not isinstance(old, dict) or not isinstance(new, dict) or old != new:
        return False
    if old.get("verified") is not True:
        return False
    since = number(old.get("valid_since"))
    if since is None:
        return False
    return all(
        number((s.get("endpoint_measurement") or {}).get("window_start")) is not None
        and s["endpoint_measurement"]["window_start"] >= since
        for s in (before, after)
    )


class VerifiedOutcomeRecorder:
    """Pairs accepted manager executions with later ready-rollout endpoint windows.

    This yields observational action-conditioned data, not randomized causal
    effects. Rejections, dry runs, mismatches and overlaps are retained as audit
    records but excluded from training. Pending work is bounded.
    """

    def __init__(
        self,
        directory: Path,
        *,
        settle_seconds: float = 15,
        max_wait_seconds: float = 300,
        max_before_age_seconds: float = 30,
        max_pending: int = 64,
    ):
        if settle_seconds < 0 or max_wait_seconds <= settle_seconds or max_pending < 1:
            raise ValueError("Invalid settling, timeout or capacity configuration")
        self.observations = InterventionLogger(directory / "observations.jsonl")
        self.executions = InterventionLogger(directory / "executions.jsonl")
        self.trials = InterventionLogger(directory / "trials.jsonl")
        self.settle, self.max_wait, self.max_before_age = (
            settle_seconds,
            max_wait_seconds,
            max_before_age_seconds,
        )
        self.max_pending = max_pending
        self.pending: dict[str, dict] = {}
        self.seen_ids: set[str] = set()
        self.eligible = self.excluded = 0

    def acknowledge(self, ack: ExecutionAcknowledgement, before: dict) -> None:
        if ack.execution_id in self.seen_ids:
            return
        self.seen_ids.add(ack.execution_id)
        if len(self.seen_ids) > 8192:
            # IDs are random UUIDs; retain only recent deduplication state.
            self.seen_ids = set(self.pending) | {ack.execution_id}
        self.executions.write(
            {"execution": ack, "before_observation_id": before.get("observation_id")}
        )
        from dataclasses import asdict

        record = {
            "schema_version": "memoir-replica-trial-v1",
            "study_design": "observational_baseline",
            "execution": asdict(ack),
            "before": before,
            "after": None,
            "eligible_for_training": False,
            "exclusion_reasons": [],
            "shadow_recommendation": False,
            "success": None,
        }
        reasons = record["exclusion_reasons"]
        if ack.controller != "memoir" or ack.decision_metadata.get("error"):
            reasons.append("not_a_verified_dreamer_decision")
        if not ack.accepted or ack.dry_run:
            reasons.append("rejected_or_dry_run")
        if ack.action not in {"scale_up", "scale_down", "maintain"}:
            reasons.append("unsupported_baseline_action")
        delta = ack.replicas_after - ack.replicas_before
        if (
            (ack.action == "scale_up" and delta != 1)
            or (ack.action == "scale_down" and delta != -1)
            or (ack.action == "maintain" and delta != 0)
        ):
            reasons.append("replica_action_mismatch")
        if (
            number(before.get("observed_at")) is None
            or not 0 <= ack.timestamp - before["observed_at"] <= self.max_before_age
        ):
            reasons.append("missing_or_stale_before_snapshot")
        dep = deployment(before, ack.deployment_name)
        if not ready(dep, ack.replicas_before):
            reasons.append("before_rollout_not_verified_ready")
        svc = next(
            (s for s in before.get("services", []) if s["name"] == ack.service), None
        )
        if not svc or svc.get("replicas") != ack.replicas_before:
            reasons.append("service_replica_snapshot_mismatch")
        measurement = measured_endpoint(before)
        if measurement is None or measurement["window_end"] > ack.timestamp:
            reasons.append("measured_before_endpoint_p95_unavailable")
        if not conditions_verified(before, before):
            reasons.append("experiment_conditions_not_verified")
        if delta != 0:
            try:
                response = json.loads(ack.kubernetes_response)
            except (TypeError, ValueError):
                response = {}
            if (
                response.get("deployment") != ack.deployment_name
                or response.get("replicas") != ack.replicas_after
            ):
                reasons.append("kubernetes_patch_acknowledgement_missing")
        # A change anywhere in the measured application scope can confound its
        # endpoint outcome, even if it targets a different service.
        if delta != 0 and ack.accepted and not ack.dry_run:
            for key, pending in list(self.pending.items()):
                pending["record"]["exclusion_reasons"].append(
                    "overlapping_verified_intervention"
                )
                self._finish(pending["record"])
                del self.pending[key]
        if reasons:
            self._finish(record)
            return
        if delta == 0 and any(
            p["record"]["execution"]["service"] == ack.service
            and p["record"]["execution"]["action"] == "maintain"
            for p in self.pending.values()
        ):
            record["exclusion_reasons"].append("duplicate_pending_maintain_window")
            self._finish(record)
            return
        if len(self.pending) >= self.max_pending:
            record["exclusion_reasons"].append("pending_capacity_exceeded")
            self._finish(record)
            return
        self.pending[ack.execution_id] = {"record": record, "ready_since": None}

    def observe(self, snapshot: dict) -> None:
        self.observations.write(snapshot)
        now = snapshot["observed_at"]
        for key, pending in list(self.pending.items()):
            record, since = pending["record"], pending["ready_since"]
            ack = record["execution"]
            record["after"] = snapshot
            current = deployment(snapshot, ack["deployment_name"])
            original = deployment(record["before"], ack["deployment_name"])
            reasons = record["exclusion_reasons"]
            if not conditions_verified(record["before"], snapshot):
                reasons.append("experiment_conditions_changed_or_unverified")
            elif now - ack["timestamp"] > self.max_wait:
                reasons.append("outcome_timeout")
            elif current is None or current.get("uid") != original.get("uid"):
                reasons.append("deployment_identity_changed")
            elif current.get("template_resources") != original.get(
                "template_resources"
            ) or current.get("template_fingerprint") != original.get(
                "template_fingerprint"
            ):
                reasons.append("heterogeneous_resource_change")
            else:
                old_others = {
                    d["name"]: (
                        d.get("uid"),
                        d.get("desired_replicas"),
                        d.get("template_resources"),
                        d.get("template_fingerprint"),
                    )
                    for d in record["before"].get("deployments", [])
                    if d["name"] != ack["deployment_name"]
                }
                new_others = {
                    d["name"]: (
                        d.get("uid"),
                        d.get("desired_replicas"),
                        d.get("template_resources"),
                        d.get("template_fingerprint"),
                    )
                    for d in snapshot.get("deployments", [])
                    if d["name"] != ack["deployment_name"]
                }
                if old_others != new_others:
                    reasons.append("other_deployment_changed")
            if reasons:
                self._finish(record)
                del self.pending[key]
                continue
            if not ready(current, ack["replicas_after"]):
                pending["ready_since"] = None
                continue
            if since is None:
                pending["ready_since"] = now
                continue
            measurement = measured_endpoint(
                snapshot, not_before=since + self.settle, allow_request_failures=True
            )
            before_measurement = measured_endpoint(record["before"])
            if (
                measurement is None
                or measurement["endpoint_service"]
                != before_measurement["endpoint_service"]
            ):
                continue
            before_rate = before_measurement["sample_count"] / (
                before_measurement["window_end"] - before_measurement["window_start"]
            )
            after_rate = measurement["sample_count"] / (
                measurement["window_end"] - measurement["window_start"]
            )
            if (
                measurement.get("metric") != before_measurement.get("metric")
                or measurement.get("selector") != before_measurement.get("selector")
                or snapshot.get("sla_threshold_ms")
                != record["before"].get("sla_threshold_ms")
                or measurement.get("traffic_stream_id")
                != before_measurement.get("traffic_stream_id")
            ):
                record["exclusion_reasons"].append(
                    "endpoint_measurement_contract_changed"
                )
            elif abs(after_rate - before_rate) / max(before_rate, 1e-6) > 0.2:
                record["exclusion_reasons"].append("workload_drift_exceeds_20_percent")
            if record["exclusion_reasons"]:
                self._finish(record)
                del self.pending[key]
                continue
            if number(snapshot.get("sla_threshold_ms"), minimum=1e-9) is None:
                continue
            if measurement.get("failed_requests", 0) > 0:
                record.update(
                    eligible_for_training=False,
                    success=False,
                    measured_outcome_kind="request_failure_window",
                )
                record["exclusion_reasons"].append(
                    "request_failure_window_not_a_latency_label"
                )
                self._finish(record)
                del self.pending[key]
                continue
            record.update(
                eligible_for_training=True,
                success=(
                    measurement["p95_latency_ms"] <= snapshot["sla_threshold_ms"]
                    and measurement.get("failed_requests", 0) == 0
                ),
                verification={
                    "ready_since": since,
                    "settle_seconds": self.settle,
                    "measurement_window_start": measurement["window_start"],
                    "measurement_id": measurement["measurement_id"],
                    "limitation": "sampled_rollout_checks; observational_not_causal",
                },
            )
            self._finish(record)
            del self.pending[key]

    def _finish(self, record: dict) -> None:
        self.trials.write(record)
        if record["eligible_for_training"]:
            self.eligible += 1
        else:
            self.excluded += 1

    def close(self) -> None:
        for pending in self.pending.values():
            pending["record"]["exclusion_reasons"].append(
                "collection_ended_before_verified_outcome"
            )
            self._finish(pending["record"])
        self.pending.clear()
