"""Policy costs in cost units (CU); no performance effects are assumed.

Resource cost is post-intervention requested cores/GiB/replicas over a fixed
hour horizon across the observed scope. Limit changes do not change requests.
Disruption/operation coefficients are explicit accounting assumptions, not
predictions of downtime. Calibrate coefficients before interpreting experiments.
"""

import math
from dataclasses import dataclass, field

from .schema import KINDS, Intervention, InterventionState


@dataclass(frozen=True)
class CostConfig:
    horizon_hours: float = 1.0
    cu_per_core_hour: float = 1.0
    cu_per_gib_hour: float = 1.0
    cu_per_replica_hour: float = 0.0
    lambda_resource: float = 1.0
    lambda_disruption: float = 1.0
    lambda_operation: float = 1.0
    disruption_cu: dict[str, float] = field(
        default_factory=lambda: {k: 0.0 if k == "maintain" else 1.0 for k in KINDS}
    )
    operation_cu: dict[str, float] = field(
        default_factory=lambda: {k: 0.0 if k == "maintain" else 0.1 for k in KINDS}
    )

    def __post_init__(self):
        values = [
            self.horizon_hours,
            self.cu_per_core_hour,
            self.cu_per_gib_hour,
            self.cu_per_replica_hour,
            self.lambda_resource,
            self.lambda_disruption,
            self.lambda_operation,
            *self.disruption_cu.values(),
            *self.operation_cu.values(),
        ]
        if (
            any(not math.isfinite(v) or v < 0 for v in values)
            or self.horizon_hours <= 0
        ):
            raise ValueError(
                "Cost coefficients must be finite and nonnegative; horizon positive"
            )


@dataclass(frozen=True)
class EstimatedCost:
    resource_cu: float | None
    disruption_cu: float | None
    operation_cu: float | None
    total_cu: float | None
    reason: str = ""
    unit: str = "CU"


def estimate(
    action: Intervention, state: InterventionState, config: CostConfig
) -> EstimatedCost:
    resource = 0.0
    for svc in state.services.values():
        replicas, cpu, mem = (
            svc.replicas,
            svc.cpu_request_millicores,
            svc.memory_request_mib,
        )
        if replicas is None or cpu is None or mem is None:
            return EstimatedCost(
                None,
                None,
                None,
                None,
                "per-replica requests and replica counts required across observed scope",
            )
        if svc.name == action.service:
            delta = action.magnitude * (1 if action.kind.endswith("up") else -1)
            if action.kind.startswith("replica"):
                replicas += delta
            elif action.kind.startswith("cpu") and action.allocation == "request":
                cpu += delta
            elif action.kind.startswith("memory") and action.allocation == "request":
                mem += delta
        if min(cpu, mem, replicas) < 0:
            return EstimatedCost(
                None, None, None, None, "negative post-intervention allocation"
            )
        resource += (
            replicas
            * config.horizon_hours
            * (
                cpu / 1000.0 * config.cu_per_core_hour
                + mem / 1024.0 * config.cu_per_gib_hour
                + config.cu_per_replica_hour
            )
        )
    disruption = config.disruption_cu.get(action.kind)
    operation = config.operation_cu.get(action.kind)
    if disruption is None or operation is None or action.service not in state.services:
        return EstimatedCost(None, None, None, None, "cost policy or service missing")
    total = (
        config.lambda_resource * resource
        + config.lambda_disruption * disruption
        + config.lambda_operation * operation
    )
    return EstimatedCost(resource, disruption, operation, total)
