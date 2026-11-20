"""Bounded, single-worker shadow orchestration; never imports Kubernetes APIs."""

from __future__ import annotations

import copy
import logging
import os
import queue
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..costs import CostConfig
from ..logger import InterventionLogger
from ..predictor import OutcomePredictor
from ..schema import DreamerDecision, InterventionState, MoPConfig
from ..telemetry import build_state
from .arbiter import CostAwareArbiter
from .base import Planner
from .dreamer_planner import DreamerPlanner
from .gate import DeterministicGate, GateModel, MemoryConditionedGate
from .graph_planner import GraphPlanner
from .recovery_planner import RecoveryPlanner
from .resource_planner import ResourcePlanner

log = logging.getLogger(__name__)


class MixtureOrchestrator:
    def __init__(
        self,
        config: MoPConfig,
        *,
        predictor: OutcomePredictor | None = None,
        gate_model: GateModel | None = None,
        costs: CostConfig | None = None,
        planners: list[Planner] | None = None,
        memory: Any = None,
        decisions_selector: Any = None,
    ):
        self.config = config
        self.planners = {
            p.planner_id: p
            for p in (
                planners
                if planners is not None
                else [
                    DreamerPlanner(),
                    ResourcePlanner(config),
                    GraphPlanner(config),
                    RecoveryPlanner(config),
                ]
            )
        }
        self.gate = (
            MemoryConditionedGate(config, gate_model)
            if config.router in {"learned", "memory_conditioned"}
            else DeterministicGate(config)
        )
        self.arbiter = CostAwareArbiter(config, predictor, costs)
        self.memory = memory
        self.decisions_selector = decisions_selector
        if config.selector == "decisions" and self.decisions_selector is None:
            from .decisions import DecisionsSelector

            self.decisions_selector = DecisionsSelector(config)

    def evaluate(self, state: InterventionState) -> dict:
        started = time.perf_counter()
        memory_ms = 0.0
        if self.memory is not None and self.config.memory_enabled:
            retrieval_start = time.perf_counter()
            state = replace(
                state,
                retrieved_memory=tuple(
                    self.memory.retrieve(state, self.config.memory_top_k)
                ),
            )
            memory_ms = (time.perf_counter() - retrieval_start) * 1000
        route_start = time.perf_counter()
        routing = self.gate.route(state)
        routing_ms = (time.perf_counter() - route_start) * 1000
        proposals, errors, execution_ms = [], {}, {}
        for name in routing.selected:
            start = time.perf_counter()
            try:
                planner = self.planners.get(name)
                if planner is None:
                    raise ValueError("selected planner unavailable")
                proposed = planner.propose(state)
                if any(p.planner != name for p in proposed):
                    raise ValueError("planner attribution mismatch")
                proposals.extend(proposed)
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
            finally:
                execution_ms[name] = (time.perf_counter() - start) * 1000
        arbitration = self.arbiter.select(state, proposals)
        selection = None
        if self.config.selector == "decisions":
            from .decisions import DecisionSelection

            try:
                selection = self.decisions_selector.select(
                    state, arbitration.evaluations
                )
                if not isinstance(selection, DecisionSelection):
                    raise TypeError("Decisions selector must return DecisionSelection")
            except Exception:
                selection = DecisionSelection(
                    "no_recommendation",
                    reason="selector_error",
                    model=self.config.decisions_model,
                )
        oscillations = 0
        for service in state.services:
            history = sorted(
                (
                    r
                    for r in state.recent_interventions
                    if r.executed
                    and r.service == service
                    and r.kind.startswith("replica")
                    and 0
                    <= state.timestamp - r.timestamp
                    <= self.config.history_window_seconds
                ),
                key=lambda r: r.timestamp,
            )
            oscillations += sum(a.kind != b.kind for a, b in zip(history, history[1:]))
        record = {
            "schema_version": "memoir-mop-v1",
            "timestamp": state.timestamp,
            "experiment_id": state.experiment_id,
            "shadow_mode": self.config.mode == "shadow",
            "state": state,
            "missing_telemetry": state.missing_telemetry,
            "selected_planners": routing.selected,
            "routing": routing,
            "proposals": proposals,
            "arbitration": arbitration,
            "planner_execution_ms": execution_ms,
            "planner_errors": errors,
            "dreamer_inference_ms": state.dreamer.execution_ms
            if state.dreamer
            else None,
            "routing_overhead_ms": routing_ms,
            "memory_retrieval_ms": memory_ms,
            "total_mop_ms": (time.perf_counter() - started) * 1000,
            "predictor_version": self.arbiter.predictor.version,
            "gate_version": routing.version,
            "config": self.config,
            "cost_config": self.arbiter.costs,
            "actual_outcome": None,
            "executed_by_mop": False,
            "metrics": {
                "measured_p95_latency_ms": state.p95_latency_ms,
                "measured_sla_violation": None
                if state.p95_latency_ms is None or state.sla_threshold_ms is None
                else state.p95_latency_ms > state.sla_threshold_ms,
                "counterfactual_prediction_error_ms": None,
                "planner_selection_regret": None,
                "recovery_time_seconds": None,
                "scaling_oscillations_in_observed_history": None
                if "recent_interventions" in state.missing_telemetry
                else oscillations,
                "history_window_seconds": self.config.history_window_seconds,
                "history_completeness": "only supplied verified executions; may be incomplete",
            },
        }
        if selection is not None:
            record.update(
                selection_method="decisions",
                selection=selection,
                selector_version=selection.version,
            )
        if self.memory is not None and self.config.memory_enabled:
            storage_start = time.perf_counter()
            for evaluation in arbitration.evaluations:
                if selection is None:
                    self.memory.record_proposal(state, evaluation)
                else:
                    self.memory.record_proposal(
                        state,
                        evaluation,
                        selection_judgment={
                            "method": "decisions",
                            "version": selection.version,
                            "status": selection.status,
                            "reason": selection.reason,
                            "confidence": selection.confidence,
                            "selected": selection.recommendation
                            == evaluation.intervention,
                            "evidence_type": selection.evidence_type,
                            "sla_effectiveness_verified": False,
                        },
                    )
            record["memory_storage_ms"] = (time.perf_counter() - storage_start) * 1000
        record["total_mop_ms"] = (time.perf_counter() - started) * 1000
        return record


class ShadowRunner:
    """One daemon worker, finite queue, drop on overload; /act never waits.

    A stuck extension consumes at most one worker. Shutdown does not wait for
    untrusted predictors/planners. No unbounded per-tick futures or threads.
    """

    def __init__(
        self,
        config: MoPConfig,
        data_dir: Path,
        *,
        orchestrator: MixtureOrchestrator | None = None,
    ):
        if not config.enabled:
            raise ValueError("ShadowRunner requires explicitly enabled configuration")
        from .memory import InterventionMemory

        self.config = config
        self.logger = InterventionLogger(data_dir / "mop" / "decisions.jsonl")
        self._data_dir = data_dir
        self._orchestrator = orchestrator
        self._memory_type = InterventionMemory
        self._queue: queue.Queue = queue.Queue(maxsize=config.queue_capacity)
        self._closed = threading.Event()
        self.accepted = self.dropped = self.failures = 0
        self._worker = threading.Thread(
            target=self._run, name="memoir-mop-shadow", daemon=True
        )
        self._worker.start()

    def submit(
        self,
        observation: dict,
        action_space: dict,
        *,
        experiment_id: str,
        timestamp: float,
        dreamer: DreamerDecision,
        hypotheses: list[dict] | None = None,
    ) -> bool:
        if self._closed.is_set() or self._queue.full():
            self.dropped += 1
            return False
        try:
            # Omit the potentially large graph embedding; workers see an isolated
            # snapshot and never touch mutable Dreamer/supervisor state.
            snapshot = copy.deepcopy(
                {
                    "observation": {
                        "metadata": observation.get("metadata", {}),
                        "graph": observation.get("graph", {}),
                    },
                    "action_space": action_space,
                    "experiment_id": experiment_id,
                    "timestamp": timestamp,
                    "dreamer": dreamer,
                    "hypotheses": hypotheses or [],
                }
            )
            snapshot["_submitted_perf"] = time.perf_counter()
            self._queue.put_nowait(snapshot)
            self.accepted += 1
            return True
        except queue.Full:
            self.dropped += 1
            return False
        except Exception:
            self.failures += 1
            return False

    def _run(self) -> None:
        while not self._closed.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                processing_start = time.perf_counter()
                submitted_perf = job.pop("_submitted_perf")
                queue_delay_ms = (processing_start - submitted_perf) * 1000
                if self._orchestrator is None:
                    memory = self._memory_type(
                        self._data_dir / "mop" / "intervention_memory.jsonl",
                        self.config.memory_capacity,
                    )
                    predictor = None
                    model_path = os.environ.get("CEB_MEMOIR_MOP_REPLICA_MODEL")
                    if model_path:
                        try:
                            from ..replica_predictor import ReplicaOutcomePredictor

                            predictor = ReplicaOutcomePredictor(Path(model_path))
                        except Exception as exc:
                            self.logger.write(
                                {
                                    "event": "replica_model_rejected",
                                    "timestamp": job["timestamp"],
                                    "experiment_id": job["experiment_id"],
                                    "shadow_mode": True,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                    self._orchestrator = MixtureOrchestrator(
                        self.config, memory=memory, predictor=predictor
                    )
                state = build_state(**job)
                record = self._orchestrator.evaluate(state)
                record["queue_delay_ms"] = queue_delay_ms
                record["worker_processing_ms"] = (
                    time.perf_counter() - processing_start
                ) * 1000
                record["runner_counters"] = {
                    "accepted": self.accepted,
                    "dropped": self.dropped,
                    "failures": self.failures,
                }
                self.logger.write(record)
            except Exception as exc:
                self.failures += 1
                try:
                    self.logger.write(
                        {
                            "event": "shadow_error",
                            "timestamp": job["timestamp"],
                            "experiment_id": job["experiment_id"],
                            "shadow_mode": True,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                except Exception:
                    log.exception("MEMOIR-MoP shadow logging failed")
            finally:
                self._queue.task_done()

    def close(self) -> None:
        self._closed.set()
