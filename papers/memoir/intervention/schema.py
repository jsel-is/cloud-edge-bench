"""Unit-explicit shadow contracts; None always means unavailable telemetry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

KINDS = (
    "maintain",
    "replica_up",
    "replica_down",
    "cpu_up",
    "cpu_down",
    "memory_up",
    "memory_down",
)
PLANNERS = ("dreamer", "resource", "graph", "recovery")


def number(value: Any, *, minimum: float = 0.0) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) and result >= minimum else None
    except (ValueError, TypeError):
        return None


@dataclass(frozen=True)
class ServiceState:
    name: str
    replicas: int | None = None
    cpu_utilization_pct: float | None = None
    memory_utilization_pct: float | None = None
    cpu_request_millicores: float | None = None  # per replica, sum of containers
    cpu_limit_millicores: float | None = None
    memory_request_mib: float | None = None
    memory_limit_mib: float | None = None
    cpu_usage_millicores: float | None = None  # per replica
    memory_usage_mib: float | None = None
    cpu_throttled_ratio: float | None = None  # throttled periods / total periods
    memory_pressure: bool | None = None
    p95_latency_ms: float | None = None  # service-local measured latency
    request_rate_rps: float | None = None
    workload_change_ratio: float | None = None  # absolute relative rate change
    min_replicas: int | None = None
    max_replicas: int | None = None
    eligible_nodes: tuple[str, ...] = ()  # caller has resolved scheduling constraints
    placement_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class NodeState:
    name: str
    allocatable_cpu_millicores: float | None = None
    allocatable_memory_mib: float | None = None
    cpu_headroom_millicores: float | None = None  # allocatable minus reserved requests
    memory_headroom_mib: float | None = None
    cpu_usage_headroom_millicores: float | None = (
        None  # allocatable minus measured usage
    )
    memory_usage_headroom_mib: float | None = None


@dataclass(frozen=True)
class NetworkLatencySample:
    """Directed node-pair probe duration, not one-way latency, RTT or P95."""

    source_node: str
    destination_node: str
    probe_duration_ms: float
    measured_at: float | None = None  # Prometheus sample timestamp, UTC seconds
    source: str = "network-prober"
    statistic: str = "single_probe_duration"


@dataclass(frozen=True)
class RecentIntervention:
    service: str
    kind: str
    timestamp: float
    executed: bool  # shadow proposals must never enter cooldown history


@dataclass(frozen=True)
class Evidence:
    service: str
    metric: str  # exact ServiceState field name with explicit units
    value: float | bool


@dataclass(frozen=True)
class BottleneckHypothesis:
    suspected_bottleneck: str
    affected_service: str
    evidence: tuple[Evidence, ...]
    recommended_planners: tuple[str, ...]
    explanation: str
    source: str = "llm_hypothesis"  # never a causal claim


@dataclass(frozen=True)
class DreamerDecision:
    service: str
    action_index: int  # completed, effective legacy decision; do not call act again
    desired_replicas: int
    execution_ms: float = 0.0


@dataclass(frozen=True)
class InterventionState:
    timestamp: float
    experiment_id: str
    target_service: str
    services: dict[str, ServiceState]
    nodes: dict[str, NodeState] = field(default_factory=dict)
    dependencies: tuple[tuple[str, str], ...] = ()  # caller -> callee, structural only
    p95_latency_ms: float | None = None  # measured end-to-end
    sla_threshold_ms: float | None = None
    recent_interventions: tuple[RecentIntervention, ...] = ()
    hypotheses: tuple[BottleneckHypothesis, ...] = ()
    retrieved_memory: tuple[dict[str, Any], ...] = ()
    missing_telemetry: tuple[str, ...] = ()
    dreamer: DreamerDecision | None = None
    network_latency_samples: tuple[NetworkLatencySample, ...] = ()
    observation_id: str | None = None
    observed_at: float | None = None
    endpoint_measurement: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Intervention:
    kind: str
    service: str
    magnitude: float = 0.0  # replicas, millicores, or MiB according to kind
    allocation: Literal["request", "limit"] | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS or not self.service:
            raise ValueError("Invalid intervention kind or service")
        if not math.isfinite(self.magnitude) or self.magnitude < 0:
            raise ValueError("Magnitude must be finite and nonnegative")
        if self.kind == "maintain":
            if self.magnitude != 0 or self.allocation is not None:
                raise ValueError("maintain has no magnitude or allocation")
        elif self.magnitude <= 0:
            raise ValueError("Intervention magnitude must be positive")
        elif self.kind.startswith("replica"):
            if self.allocation is not None or not float(self.magnitude).is_integer():
                raise ValueError("Replica magnitude must be an integer")
        elif self.allocation not in ("request", "limit"):
            raise ValueError(
                "CPU/memory intervention must distinguish request from limit"
            )

    @property
    def key(self) -> tuple:
        return self.kind, self.service, self.magnitude, self.allocation


@dataclass(frozen=True)
class Proposal:
    planner: str
    intervention: Intervention
    explanation: str
    evidence: tuple[Evidence, ...] = ()
    evidence_type: str = (
        "observational"  # structural, observational, or recovery_policy
    )


@dataclass(frozen=True)
class MoPConfig:
    enabled: bool = False
    mode: str = "shadow"
    router: str = (
        "deterministic"  # deterministic, all, static, learned, memory_conditioned
    )
    top_k: int = 2
    static_planners: tuple[str, ...] = ("dreamer", "resource", "graph", "recovery")
    memory_enabled: bool = True
    llm_assisted: bool = False
    arbitration: str = "cost_aware"  # latency_only still enforces SLA
    cpu_step_millicores: float = 250.0
    memory_step_mib: float = 128.0
    replica_step: int = 1  # P1 always preserves the actual legacy decision
    max_cpu_millicores: float | None = None
    max_memory_mib: float | None = None
    cooldown_seconds: float = 30.0
    history_window_seconds: float = 300.0
    queue_capacity: int = 2
    memory_capacity: int = 4096
    memory_top_k: int = 5
    temperature: float = 1.0
    gate_cost_weight: float = 1.0
    gate_time_weight: float = 1.0
    uncertainty_multiplier: float = 2.0
    max_prediction_age_seconds: float = 60.0
    selector: str = "predictor"  # decisions is an optional shadow judgment policy
    decisions_model: str = "gpt-6-luna"
    decisions_timeout_seconds: float = 5.0
    decisions_interval_seconds: float = 30.0
    decisions_max_state_age_seconds: float = 60.0
    decisions_max_input_bytes: int = 65536
    decisions_max_response_bytes: int = 65536
    decisions_max_candidates: int = 32
    decisions_min_confidence: float = 0.0  # experimental threshold, not SLA confidence

    def __post_init__(self) -> None:
        if self.mode not in {"shadow", "active"}:
            raise ValueError("Unsupported MoP mode (expected shadow or active)")
        if self.router not in {
            "deterministic",
            "all",
            "static",
            "learned",
            "memory_conditioned",
        }:
            raise ValueError("Unsupported router")
        if self.arbitration not in {"cost_aware", "latency_only"}:
            raise ValueError("Unsupported arbitration")
        if self.selector not in {"predictor", "decisions"}:
            raise ValueError("Unsupported MoP selector")
        if not self.decisions_model.strip():
            raise ValueError("Decisions model must be specified")
        for value in (
            self.decisions_timeout_seconds,
            self.decisions_interval_seconds,
            self.decisions_max_state_age_seconds,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Decisions durations must be finite and positive")
        for value in (
            self.decisions_max_input_bytes,
            self.decisions_max_response_bytes,
            self.decisions_max_candidates,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Decisions bounds must be positive integers")
        if (
            not math.isfinite(self.decisions_min_confidence)
            or not 0 <= self.decisions_min_confidence <= 1
        ):
            raise ValueError("Decisions confidence threshold must be in [0, 1]")
        if self.top_k not in (1, 2, 3, 4) or self.queue_capacity < 1:
            raise ValueError("top_k must be 1..4 and queue_capacity positive")
        for value in (
            self.cpu_step_millicores,
            self.memory_step_mib,
            self.replica_step,
            self.temperature,
            self.max_prediction_age_seconds,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "Steps, temperature and prediction age must be positive"
                )
        if not float(self.replica_step).is_integer():
            raise ValueError("replica_step must be integral")
        for value in (
            self.cooldown_seconds,
            self.history_window_seconds,
            self.uncertainty_multiplier,
            self.gate_cost_weight,
            self.gate_time_weight,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Weights and durations must be finite and nonnegative")
        if self.memory_capacity < 1 or self.memory_top_k < 1:
            raise ValueError("Memory sizes must be positive")
        if not self.static_planners or any(
            p not in PLANNERS for p in self.static_planners
        ):
            raise ValueError("Invalid static planner set")
        for value in (self.max_cpu_millicores, self.max_memory_mib):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Allocation maxima must be positive")

    @classmethod
    def from_env(cls) -> MoPConfig:
        import os

        def flag(name, default):
            return os.environ.get(name, str(default)).lower() in {
                "1",
                "true",
                "yes",
                "on",
            }

        return cls(
            enabled=flag("CEB_MEMOIR_MOP_ENABLED", False),
            mode=os.environ.get("CEB_MEMOIR_MOP_MODE", "shadow"),
            router=os.environ.get("CEB_MEMOIR_MOP_ROUTER", "deterministic"),
            top_k=int(os.environ.get("CEB_MEMOIR_MOP_TOP_K", "2")),
            llm_assisted=flag("CEB_MEMOIR_MOP_LLM_ASSISTED", False),
            memory_enabled=flag("CEB_MEMOIR_MOP_MEMORY", True),
            arbitration=os.environ.get("CEB_MEMOIR_MOP_ARBITRATION", "cost_aware"),
            selector=os.environ.get("CEB_MEMOIR_MOP_SELECTOR", "predictor"),
            decisions_model=os.environ.get(
                "CEB_MEMOIR_MOP_DECISIONS_MODEL", "gpt-6-luna"
            ),
            decisions_timeout_seconds=float(
                os.environ.get("CEB_MEMOIR_MOP_DECISIONS_TIMEOUT_SECONDS", "5")
            ),
            decisions_interval_seconds=float(
                os.environ.get("CEB_MEMOIR_MOP_DECISIONS_INTERVAL_SECONDS", "30")
            ),
            decisions_max_state_age_seconds=float(
                os.environ.get("CEB_MEMOIR_MOP_DECISIONS_MAX_STATE_AGE_SECONDS", "60")
            ),
            decisions_min_confidence=float(
                os.environ.get("CEB_MEMOIR_MOP_DECISIONS_MIN_CONFIDENCE", "0")
            ),
        )
