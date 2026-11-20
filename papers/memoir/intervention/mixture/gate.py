"""Evidence routing, plus a future trained utility-model contract.

Learned estimates must come from a trained model; empirical memory statistics
alone do not establish planner success probabilities or counterfactual utility.
"""

import math
from dataclasses import dataclass, field
from typing import Protocol

from ..schema import PLANNERS, InterventionState, MoPConfig
from .graph_planner import latency_evidence
from .recovery_planner import recovery_reasons


@dataclass(frozen=True)
class PlannerUtilityEstimate:
    planner: str
    success_probability: float
    expected_cost_cu: float
    expected_time_ms: float


class GateModel(Protocol):
    version: str
    trained: bool

    def estimate(
        self, state: InterventionState, memory: tuple[dict, ...]
    ) -> list[PlannerUtilityEstimate]: ...


@dataclass(frozen=True)
class GateTrainingRecord:
    state: dict
    retrieved_memory_ids: tuple[str, ...]
    planner: str
    experiment_id: str
    timestamp: float
    executed: bool
    measured_success: bool | None
    measured_cost_cu: float | None
    execution_ms: float
    selection_propensity: float | None = (
        None  # observational routing has selection bias
    )


@dataclass(frozen=True)
class Routing:
    selected: tuple[str, ...]
    scores: dict[str, float]
    reasons: dict[str, list[str]]
    version: str = "deterministic-v1"
    weights: dict[str, float] = field(default_factory=dict)
    fallback_reason: str | None = None


class DeterministicGate:
    version = "deterministic-v1"

    def __init__(self, config: MoPConfig):
        self.config = config

    def route(self, state: InterventionState) -> Routing:
        scores = {p: 0.0 for p in PLANNERS}
        scores["dreamer"] = 1.0
        reasons = {p: [] for p in PLANNERS}
        reasons["dreamer"].append("existing replica policy available")
        for svc in state.services.values():
            if svc.cpu_throttled_ratio is not None and svc.cpu_throttled_ratio > 0.1:
                scores["resource"] = max(scores["resource"], 4.0)
                reasons["resource"].append(f"{svc.name}: measured CPU throttling")
            if svc.memory_pressure is True:
                scores["resource"] = max(scores["resource"], 4.0)
                reasons["resource"].append(f"{svc.name}: measured memory pressure")
            if (
                svc.workload_change_ratio is not None
                and svc.workload_change_ratio > 0.3
            ):
                scores["dreamer"] = 4.0
                reasons["dreamer"].append(f"{svc.name}: rapid measured workload change")
        if latency_evidence(state):
            scores["graph"] = 4.0
            reasons["graph"].append(
                "downstream measured latency during end-to-end SLA breach"
            )
        recovery = recovery_reasons(state, self.config)
        if recovery:
            scores["recovery"] = 5.0
            reasons["recovery"].extend(recovery)
        if self.config.llm_assisted:
            for hypothesis in state.hypotheses:
                for planner in hypothesis.recommended_planners:
                    scores[planner] += 0.5
                    reasons[planner].append(
                        "telemetry-validated LLM hypothesis (not causal evidence)"
                    )
        ranked = sorted(PLANNERS, key=lambda p: (-scores[p], PLANNERS.index(p)))
        if self.config.router == "all":
            selected = PLANNERS
        elif self.config.router == "static":
            selected = tuple(dict.fromkeys(self.config.static_planners))[
                : self.config.top_k
            ]
        else:
            selected = tuple(ranked[: self.config.top_k])
        return Routing(selected, scores, reasons)


class MemoryConditionedGate:
    """Uses U=P(success)-lambda_c*C-lambda_t*T and stable softmax only if trained."""

    def __init__(self, config: MoPConfig, model: GateModel | None = None):
        self.config, self.model = config, model
        self.fallback = DeterministicGate(config)

    def route(self, state: InterventionState) -> Routing:
        try:
            if self.model is None or not self.model.trained:
                raise ValueError("learned gate unavailable or untrained")
            memory = (
                state.retrieved_memory
                if self.config.router == "memory_conditioned"
                else ()
            )
            estimates = self.model.estimate(state, memory)
            scores = {}
            for e in estimates:
                if (
                    e.planner not in PLANNERS
                    or e.planner in scores
                    or not all(
                        math.isfinite(v)
                        for v in (
                            e.success_probability,
                            e.expected_cost_cu,
                            e.expected_time_ms,
                        )
                    )
                    or not 0 <= e.success_probability <= 1
                    or min(e.expected_cost_cu, e.expected_time_ms) < 0
                ):
                    raise ValueError("invalid learned utility estimates")
                scores[e.planner] = (
                    e.success_probability
                    - self.config.gate_cost_weight * e.expected_cost_cu
                    - self.config.gate_time_weight * e.expected_time_ms
                )
                if not math.isfinite(scores[e.planner]):
                    raise ValueError("nonfinite learned utility")
            if set(scores) != set(PLANNERS):
                raise ValueError("incomplete learned utility estimates")
            peak = max(scores.values())
            exp = {
                p: math.exp((u - peak) / self.config.temperature)
                for p, u in scores.items()
            }
            weights = {p: v / sum(exp.values()) for p, v in exp.items()}
            selected = tuple(
                sorted(PLANNERS, key=lambda p: (-scores[p], PLANNERS.index(p)))[
                    : self.config.top_k
                ]
            )
            return Routing(
                selected,
                scores,
                {p: ["trained utility model"] for p in PLANNERS},
                self.model.version,
                weights,
            )
        except Exception as exc:
            base = self.fallback.route(state)
            return Routing(
                base.selected,
                base.scores,
                base.reasons,
                base.version,
                fallback_reason=str(exc),
            )
