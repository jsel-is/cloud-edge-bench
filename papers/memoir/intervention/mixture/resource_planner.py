"""P2 uses throttling/pressure and measured allocation headroom, not utilization alone."""

from ..candidates import candidate
from ..schema import Evidence, InterventionState, MoPConfig, Proposal


class ResourcePlanner:
    planner_id = "resource"

    def __init__(self, config: MoPConfig):
        self.config = config

    def propose(self, state: InterventionState) -> list[Proposal]:
        proposals = []
        for svc in state.services.values():

            def add(kind, allocation, metric, value, explanation):
                proposals.append(
                    Proposal(
                        self.planner_id,
                        candidate(kind, svc.name, self.config, allocation=allocation),
                        explanation,
                        (Evidence(svc.name, metric, value),),
                    )
                )

            if svc.cpu_throttled_ratio is not None and svc.cpu_throttled_ratio > 0.1:
                if svc.cpu_limit_millicores is not None:
                    add(
                        "cpu_up",
                        "limit",
                        "cpu_throttled_ratio",
                        svc.cpu_throttled_ratio,
                        "Measured CPU throttling; consider a higher limit, separately from scheduling request",
                    )
                if (
                    svc.cpu_request_millicores is not None
                    and svc.cpu_limit_millicores is not None
                    and svc.cpu_usage_millicores is not None
                    and svc.cpu_usage_millicores > svc.cpu_request_millicores
                    and svc.cpu_request_millicores < svc.cpu_limit_millicores
                ):
                    add(
                        "cpu_up",
                        "request",
                        "cpu_usage_millicores",
                        svc.cpu_usage_millicores,
                        "Throttling with usage above reservation; consider a larger scheduling request, without assuming it removes quota throttling",
                    )
            if svc.memory_pressure is True:
                if svc.memory_limit_mib is not None:
                    add(
                        "memory_up",
                        "limit",
                        "memory_pressure",
                        True,
                        "Measured memory pressure; consider a higher memory limit",
                    )
                if (
                    svc.memory_request_mib is not None
                    and svc.memory_limit_mib is not None
                    and svc.memory_request_mib < svc.memory_limit_mib
                ):
                    add(
                        "memory_up",
                        "request",
                        "memory_pressure",
                        True,
                        "Consider additional memory reservation under measured pressure",
                    )
            # Stable, measured low usage can suggest a smaller reservation. No
            # claim of latency benefit is made; effectiveness still needs a model.
            if (
                svc.workload_change_ratio is not None
                and svc.workload_change_ratio <= 0.1
            ):
                for resource, unit, step in (
                    ("cpu", "millicores", self.config.cpu_step_millicores),
                    ("memory", "mib", self.config.memory_step_mib),
                ):
                    request = getattr(svc, f"{resource}_request_{unit}")
                    usage = getattr(svc, f"{resource}_usage_{unit}")
                    pressure_free = (
                        (
                            svc.cpu_throttled_ratio is not None
                            and svc.cpu_throttled_ratio <= 0.01
                        )
                        if resource == "cpu"
                        else svc.memory_pressure is False
                    )
                    if (
                        pressure_free
                        and request is not None
                        and usage is not None
                        and usage < request - step
                    ):
                        add(
                            f"{resource}_down",
                            "request",
                            f"{resource}_usage_{unit}",
                            usage,
                            "Stable workload with measured usage below the proposed reservation",
                        )
        return proposals
