"""Declared experiment arms and measurement requirements, not experimental results."""

from dataclasses import dataclass, replace

from .schema import MoPConfig


def experiment_config(
    variant: str, *, top_k: int = 2, arbitration: str = "cost_aware"
) -> MoPConfig:
    base = MoPConfig(enabled=True, top_k=top_k, arbitration=arbitration)
    if variant == "original":
        return replace(base, enabled=False)
    if variant == "static":
        return replace(base, router="static", memory_enabled=False)
    if variant == "all_planners":
        return replace(base, router="all", top_k=4)
    if variant == "learned":
        return replace(base, router="learned", memory_enabled=False)
    if variant == "memory_conditioned":
        return replace(base, router="memory_conditioned")
    if variant == "llm_assisted":
        return replace(base, llm_assisted=True)
    if variant == "deterministic":
        return base
    if variant == "decisions":
        return replace(base, selector="decisions")
    raise ValueError(f"Unknown experiment variant: {variant}")


@dataclass(frozen=True)
class ExperimentMetrics:
    """Unmeasured metrics stay None, particularly counterfactual error/regret."""

    p95_latency_ms: float | None = None
    sla_violation_rate: float | None = None
    cpu_consumption_core_seconds: float | None = None
    memory_consumption_gib_seconds: float | None = None
    intervention_cost_cu: float | None = None
    planner_execution_ms: float | None = None
    routing_overhead_ms: float | None = None
    counterfactual_prediction_error_ms: float | None = None
    planner_selection_regret: float | None = None
    recovery_time_seconds: float | None = None
    scaling_oscillations: int | None = None
