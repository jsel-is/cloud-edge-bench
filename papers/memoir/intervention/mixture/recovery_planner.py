"""P4 advisory recovery policies remain separate from mandatory safety validation."""

from ..candidates import candidate
from ..schema import InterventionState, MoPConfig, Proposal


def recovery_reasons(state: InterventionState, config: MoPConfig) -> list[str]:
    reasons = []
    svc = state.services.get(state.target_service)
    if (
        svc is None
        or svc.replicas is None
        or state.p95_latency_ms is None
        or "recent_interventions" in state.missing_telemetry
    ):
        reasons.append("uncertain critical telemetry")
    recent = sorted(
        [
            r
            for r in state.recent_interventions
            if r.executed
            and r.kind != "maintain"
            and r.service == state.target_service
            and 0 <= state.timestamp - r.timestamp <= config.history_window_seconds
        ],
        key=lambda r: r.timestamp,
    )
    if recent and state.timestamp - recent[-1].timestamp < config.cooldown_seconds:
        reasons.append("cooldown after measured executed intervention")
    if len(recent) >= 3:
        reasons.append("repeated interventions in recovery window")
    if any(
        a.kind.rsplit("_", 1)[0] == b.kind.rsplit("_", 1)[0]
        and a.kind.endswith("up") != b.kind.endswith("up")
        for a, b in zip(recent, recent[1:])
    ):
        reasons.append("recent intervention oscillation")
    return reasons


class RecoveryPlanner:
    planner_id = "recovery"

    def __init__(self, config: MoPConfig):
        self.config = config

    def propose(self, state: InterventionState) -> list[Proposal]:
        reasons = recovery_reasons(state, self.config)
        return [
            Proposal(
                self.planner_id,
                candidate("maintain", state.target_service, self.config),
                "; ".join(reasons)
                if reasons
                else "No recovery intervention supported; retain current allocation",
                evidence_type="recovery_policy",
            )
        ]
