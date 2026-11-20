"""P3: dependency plus measured latency is association, never causal evidence."""

from ..candidates import candidate
from ..schema import Evidence, InterventionState, MoPConfig, Proposal


def downstream(state: InterventionState) -> set[str]:
    found = {state.target_service}
    pending = [state.target_service]
    while pending:
        source = pending.pop()
        for caller, callee in state.dependencies:
            if caller == source and callee not in found:
                found.add(callee)
                pending.append(callee)
    return found - {state.target_service}


def latency_evidence(state: InterventionState) -> list[str]:
    if (
        state.p95_latency_ms is None
        or state.sla_threshold_ms is None
        or state.p95_latency_ms <= state.sla_threshold_ms
    ):
        return []
    return sorted(
        [
            name
            for name in downstream(state)
            if name in state.services
            and state.services[name].p95_latency_ms is not None
            and state.services[name].p95_latency_ms > 0
        ],
        key=lambda name: (-state.services[name].p95_latency_ms, name),
    )


class GraphPlanner:
    planner_id = "graph"

    def __init__(self, config: MoPConfig):
        self.config = config

    def propose(self, state: InterventionState) -> list[Proposal]:
        return [
            Proposal(
                self.planner_id,
                candidate("replica_up", name, self.config),
                "Downstream dependency has measured latency during end-to-end SLA violation; association only, effectiveness unestablished",
                (
                    Evidence(
                        name, "p95_latency_ms", state.services[name].p95_latency_ms
                    ),
                ),
                "dependency_and_observation_not_causal",
            )
            for name in latency_evidence(state)
        ]
