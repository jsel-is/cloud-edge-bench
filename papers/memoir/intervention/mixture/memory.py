"""Separate append-only intervention memory; failures and unknowns are retained."""

from __future__ import annotations

import json
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

from ..logger import InterventionLogger, serializable
from ..schema import InterventionState, number
from .arbiter import CandidateEvaluation


@dataclass(frozen=True)
class MeasuredOutcome:
    measurement_id: str
    timestamp: float
    p95_latency_ms: float | None = None  # measured end-to-end P95, not a prediction
    sla_violation_rate: float | None = None
    cpu_consumption_core_seconds: float | None = None
    memory_consumption_gib_seconds: float | None = None
    recovery_time_seconds: float | None = None
    scaling_oscillations: int | None = None


@dataclass(frozen=True)
class InterventionExperience:
    record_id: str
    timestamp: float
    experiment_id: str
    infrastructure_state: dict
    planner_ids: tuple[str, ...]
    proposed_intervention: dict
    predicted_outcome: dict
    actual_outcome: dict | None
    intervention_cost: dict
    prediction_error_ms: float | None = None
    success: bool | None = None
    executed: bool = False
    execution_id: str | None = None
    shadow_mode: bool = True
    selection_judgment: dict | None = (
        None  # unvalidated policy choice, never outcome evidence
    )


class InterventionMemory:
    def __init__(self, path: Path, capacity: int = 4096):
        if capacity < 1:
            raise ValueError("Memory capacity must be positive")
        self.path, self.capacity = path, capacity
        self._lock = threading.RLock()
        self._items: OrderedDict[str, dict] = OrderedDict()
        self.load_errors = 0
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    try:
                        record = json.loads(line)
                        self._validate(record)
                        self._retain(record)
                    except (ValueError, KeyError, TypeError):
                        self.load_errors += 1  # e.g. interrupted final append
        self.logger = InterventionLogger(path)

    @staticmethod
    def _validate(record: dict) -> None:
        if record.get("shadow_mode", True) and (
            record.get("executed") or record.get("execution_id")
        ):
            raise ValueError(
                "A shadow recommendation is never an executed intervention"
            )
        if (
            record.get("prediction_error_ms") is not None
            and record.get("actual_outcome") is None
        ):
            raise ValueError("Prediction errors require measured outcomes")
        if (
            not record["record_id"]
            or not record["planner_ids"]
            or number(record["timestamp"]) is None
        ):
            raise ValueError("Experience identity/timestamp missing")
        if (
            record.get("success") is not None
            or record.get("actual_outcome") is not None
        ):
            outcome = record.get("actual_outcome") or {}
            if (
                record.get("shadow_mode", True)
                or not record.get("executed")
                or not record.get("execution_id")
                or not outcome.get("measurement_id")
                or number(outcome.get("timestamp")) is None
                or outcome["timestamp"] < record["timestamp"]
            ):
                raise ValueError(
                    "Outcomes require an identified, executed non-shadow intervention and later measurement"
                )
            if not any(
                number(outcome.get(key)) is not None
                for key in (
                    "p95_latency_ms",
                    "sla_violation_rate",
                    "cpu_consumption_core_seconds",
                    "memory_consumption_gib_seconds",
                    "recovery_time_seconds",
                    "scaling_oscillations",
                )
            ):
                raise ValueError("Actual outcomes require at least one measured metric")
        if record.get("success") is not None and not isinstance(
            record["success"], bool
        ):
            raise ValueError("Success must be measured boolean or unknown")

    def _retain(self, record: dict) -> None:
        self._items[record["record_id"]] = record
        self._items.move_to_end(record["record_id"])
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def append(self, experience: InterventionExperience) -> None:
        record = serializable(experience)
        self._validate(record)
        with self._lock:
            self.logger.write(record)
            self._retain(record)

    def record_proposal(
        self,
        state: InterventionState,
        evaluation: CandidateEvaluation,
        *,
        selection_judgment: dict | None = None,
    ) -> str:
        record_id = uuid.uuid4().hex
        self.append(
            InterventionExperience(
                record_id,
                state.timestamp,
                state.experiment_id,
                serializable(replace(state, retrieved_memory=())),
                evaluation.planners,
                serializable(evaluation.intervention),
                serializable(evaluation.prediction),
                None,
                serializable(evaluation.cost),
                selection_judgment=selection_judgment,
            )
        )
        return record_id

    def record_outcome(
        self,
        record_id: str,
        outcome: MeasuredOutcome,
        *,
        execution_id: str,
        success: bool,
    ) -> None:
        """For externally verified experiments only; shadow records cannot gain outcomes.

        Register an executed, non-shadow experience through append() first.
        Matching by service/time alone would conflate interventions and is forbidden.
        """
        with self._lock:
            current = dict(self._items[record_id])
            if (
                current["shadow_mode"]
                or not current["executed"]
                or current["execution_id"] != execution_id
            ):
                raise ValueError(
                    "Cannot attribute an outcome to a shadow/unmatched execution"
                )
            current["actual_outcome"] = serializable(outcome)
            current["success"] = success
            prediction = current["predicted_outcome"]
            mean = (
                number(prediction.get("p95_latency_ms"))
                if prediction.get("available")
                else None
            )
            if mean is not None and outcome.p95_latency_ms is not None:
                current["prediction_error_ms"] = outcome.p95_latency_ms - mean
            self.append(InterventionExperience(**current))

    def retrieve(self, state: InterventionState, top_k: int = 5) -> list[dict]:
        svc = state.services.get(state.target_service)
        if svc is None:
            return []
        metrics = {
            "cpu_utilization_pct": 100.0,
            "memory_utilization_pct": 100.0,
            "replicas": 10.0,
            "request_rate_rps": 100.0,
            "p95_latency_ms": 200.0,
        }
        ranked = []
        with self._lock:
            for record in self._items.values():
                old = (
                    record["infrastructure_state"]
                    .get("services", {})
                    .get(state.target_service)
                )
                if old is None or record["timestamp"] > state.timestamp:
                    continue
                distances = [
                    (getattr(svc, key) - old[key]) / scale
                    for key, scale in metrics.items()
                    if getattr(svc, key) is not None
                    and number(old.get(key)) is not None
                ]
                if not distances:
                    continue
                distance = math.sqrt(sum(d * d for d in distances) / len(distances))
                # Summary avoids recursively embedding older memory into new state.
                summary = {
                    k: record[k]
                    for k in (
                        "record_id",
                        "timestamp",
                        "experiment_id",
                        "planner_ids",
                        "proposed_intervention",
                        "predicted_outcome",
                        "actual_outcome",
                        "intervention_cost",
                        "prediction_error_ms",
                        "success",
                        "executed",
                        "shadow_mode",
                    )
                }
                summary["selection_judgment"] = record.get("selection_judgment")
                outcome = summary["actual_outcome"]
                if outcome is not None and outcome["timestamp"] > state.timestamp:
                    # Offline replays cannot see outcomes from their future.
                    summary.update(
                        actual_outcome=None, prediction_error_ms=None, success=None
                    )
                summary["state_distance"] = distance
                ranked.append(
                    (distance, -record["timestamp"], record["record_id"], summary)
                )
        return [item[-1] for item in sorted(ranked)[: max(0, top_k)]]

    def planner_statistics(self) -> dict[str, dict]:
        stats = {}
        with self._lock:
            for record in self._items.values():
                for planner in record["planner_ids"]:
                    row = stats.setdefault(
                        planner,
                        {
                            "proposals": 0,
                            "measured_trials": 0,
                            "successes": 0,
                            "failures": 0,
                        },
                    )
                    row["proposals"] += 1
                    if (
                        not record["shadow_mode"]
                        and record["executed"]
                        and record["actual_outcome"] is not None
                        and record["success"] is not None
                    ):
                        row["measured_trials"] += 1
                        row["successes" if record["success"] else "failures"] += 1
        return stats
