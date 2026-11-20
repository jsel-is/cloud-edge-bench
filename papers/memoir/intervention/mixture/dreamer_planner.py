"""P1 adapts the completed legacy Dreamer result without inference or training."""

from ..schema import Intervention, InterventionState, Proposal


class DreamerPlanner:
    planner_id = "dreamer"

    def propose(self, state: InterventionState) -> list[Proposal]:
        decision = state.dreamer
        if decision is None:
            return []
        svc = state.services.get(decision.service)
        if svc is None or svc.replicas is None:
            return []
        # Preserve the authoritative desired replica count, including bounds
        # clipping; do not pretend it was a different configurable step.
        delta = decision.desired_replicas - svc.replicas
        if decision.action_index == 1:
            action = Intervention("maintain", decision.service)
        else:
            if delta == 0:
                action = Intervention("maintain", decision.service)
            else:
                action = Intervention(
                    "replica_up" if delta > 0 else "replica_down",
                    decision.service,
                    abs(delta),
                )
        return [
            Proposal(
                self.planner_id,
                action,
                "Adapted completed Dreamer decision; no additional policy call",
            )
        ]
