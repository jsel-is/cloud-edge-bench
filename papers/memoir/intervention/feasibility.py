"""Advisory feasibility is three-valued and never replaces mandatory safety."""

from dataclasses import dataclass
from typing import Literal

from .schema import Intervention, InterventionState, MoPConfig


@dataclass(frozen=True)
class Feasibility:
    status: Literal["feasible", "infeasible", "unknown"]
    reason: str


def check(
    action: Intervention, state: InterventionState, config: MoPConfig
) -> Feasibility:
    def result(status, reason):
        return Feasibility(status, reason)

    svc = state.services.get(action.service)
    if svc is None:
        return result("unknown", "service telemetry missing")
    if action.kind == "maintain":
        return result("feasible", "no resource change")
    replicas = svc.replicas
    if replicas is None or replicas < 1:
        return result("unknown", "running replica count missing")
    up = action.kind.endswith("up")
    if action.kind.startswith("replica"):
        desired = replicas + (action.magnitude if up else -action.magnitude)
        if svc.min_replicas is None or svc.max_replicas is None:
            return result("unknown", "replica bounds missing")
        if not svc.min_replicas <= desired <= svc.max_replicas:
            return result("infeasible", "replica bounds exceeded")
        if not up:
            return result(
                "feasible", "within replica bounds; effectiveness evaluated separately"
            )
        cpu, mem = svc.cpu_request_millicores, svc.memory_request_mib
        if cpu is None or mem is None or not svc.eligible_nodes:
            return result("unknown", "replica requests or eligible nodes missing")
        # Conservative packing proof: all new replicas fit one eligible node.
        known = []
        for name in svc.eligible_nodes:
            node = state.nodes.get(name)
            if (
                node
                and node.cpu_headroom_millicores is not None
                and node.memory_headroom_mib is not None
            ):
                known.append(node)
                if (
                    node.cpu_headroom_millicores >= cpu * action.magnitude
                    and node.memory_headroom_mib >= mem * action.magnitude
                ):
                    return result(
                        "feasible", "eligible node has sufficient reservation headroom"
                    )
        if len(known) != len(svc.eligible_nodes):
            return result("unknown", "eligible node headroom missing")
        if action.magnitude > 1:
            return result("unknown", "multi-node packing has not been established")
        return result("infeasible", "insufficient eligible node reservation headroom")

    resource = "cpu" if action.kind.startswith("cpu") else "memory"
    unit = "millicores" if resource == "cpu" else "mib"
    request = getattr(svc, f"{resource}_request_{unit}")
    limit = getattr(svc, f"{resource}_limit_{unit}")
    usage = getattr(svc, f"{resource}_usage_{unit}")
    current = request if action.allocation == "request" else limit
    if current is None or request is None or limit is None:
        return result("unknown", "separate request and limit measurements required")
    desired = current + (action.magnitude if up else -action.magnitude)
    if desired <= 0:
        return result("infeasible", "allocation must remain positive")
    new_request = desired if action.allocation == "request" else request
    new_limit = desired if action.allocation == "limit" else limit
    if new_request > new_limit:
        return result("infeasible", "request exceeds limit")
    maximum = config.max_cpu_millicores if resource == "cpu" else config.max_memory_mib
    if maximum is not None and max(new_request, new_limit) > maximum:
        return result("infeasible", "configured allocation maximum exceeded")
    if not up:
        if usage is None:
            return result(
                "unknown", "usage measurement required for allocation decrease"
            )
        if usage > desired:
            return result(
                "infeasible", "decrease would place allocation below observed usage"
            )
        return result("feasible", "allocation decrease above measured usage")
    if action.allocation == "limit":
        if maximum is None:
            return result("unknown", "allocation ceiling required for limit increase")
        # Assess worst-case newly allowed use, not reservation headroom.
        if usage is None:
            return result("unknown", "measured usage required for limit increase")
        if usage > desired:
            return result("infeasible", "new limit remains below measured usage")
        if not svc.placement_counts or sum(svc.placement_counts.values()) != replicas:
            return result(
                "unknown", "complete replica placement required for limit increase"
            )
        for name, count in svc.placement_counts.items():
            node = state.nodes.get(name)
            headroom = getattr(node, f"{resource}_usage_headroom_{unit}", None)
            if headroom is None:
                return result("unknown", "physical usage headroom missing")
            if headroom < max(0.0, desired - usage) * count:
                return result(
                    "infeasible", "worst-case limit usage exceeds physical headroom"
                )
        return result(
            "feasible", "limit increase within ceiling and physical usage headroom"
        )
    placements = svc.placement_counts
    if not placements or sum(placements.values()) != replicas:
        return result(
            "unknown", "complete replica placement required for vertical increase"
        )
    for name, count in placements.items():
        node = state.nodes.get(name)
        headroom = getattr(node, f"{resource}_headroom_{unit}", None)
        if headroom is None:
            return result("unknown", "node reservation headroom missing")
        if headroom < action.magnitude * count:
            return result("infeasible", "node reservation capacity exceeded")
    return result("feasible", "request increase fits all current placements")
