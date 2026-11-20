"""Select minimum accounting cost among established feasible, SLA-effective actions."""

from dataclasses import dataclass

from ..costs import CostConfig, EstimatedCost, estimate
from ..feasibility import Feasibility, check
from ..predictor import OutcomePredictor, Prediction, UnavailablePredictor
from ..schema import Intervention, InterventionState, MoPConfig, Proposal, number


@dataclass(frozen=True)
class CandidateEvaluation:
    intervention: Intervention
    planners: tuple[str, ...]
    feasibility: Feasibility
    prediction: Prediction
    cost: EstimatedCost
    conservative_p95_ms: float | None
    accepted: bool
    rejection_reasons: tuple[str, ...]


@dataclass(frozen=True)
class Arbitration:
    status: str
    recommendation: Intervention | None
    evaluations: tuple[CandidateEvaluation, ...]
    reason: str


class CostAwareArbiter:
    def __init__(
        self,
        config: MoPConfig,
        predictor: OutcomePredictor | None = None,
        costs: CostConfig | None = None,
    ):
        self.config = config
        self.predictor = predictor or UnavailablePredictor()
        self.costs = costs or CostConfig()

    def select(
        self, state: InterventionState, proposals: list[Proposal]
    ) -> Arbitration:
        unique: dict[tuple, tuple[Intervention, set[str]]] = {}
        for proposal in proposals:
            action = proposal.intervention
            if action.key not in unique:
                unique[action.key] = (action, set())
            unique[action.key][1].add(proposal.planner)
        evaluations = []
        for action, planners in unique.values():
            feasible = check(action, state, self.config)
            cost = estimate(action, state, self.costs)
            reasons = []
            if feasible.status != "feasible":
                reasons.append(f"feasibility_{feasible.status}: {feasible.reason}")
            prediction = Prediction(reason="not evaluated: feasibility not established")
            if feasible.status == "feasible" and self.predictor.trained is not True:
                prediction = Prediction(
                    reason="trained counterfactual model unavailable"
                )
            elif feasible.status == "feasible":
                try:
                    prediction = self.predictor.predict(state, action)
                    if not isinstance(prediction, Prediction):
                        raise TypeError("predictor must return a Prediction")
                except Exception as exc:
                    prediction = Prediction(
                        reason=f"predictor_error: {type(exc).__name__}: {exc}"
                    )
            upper = None
            if self.predictor.trained is not True or prediction.available is not True:
                reasons.append(f"prediction_unavailable: {prediction.reason}")
            elif prediction.metric != "end_to_end_p95_ms":
                reasons.append("prediction metric is not end-to-end P95 latency")
            elif (
                number(prediction.p95_latency_ms) is None
                or number(prediction.predicted_at) is None
            ):
                reasons.append("prediction value or timestamp invalid")
            elif (
                not 0
                <= state.timestamp - prediction.predicted_at
                <= self.config.max_prediction_age_seconds
            ):
                reasons.append("prediction stale or from future")
            else:
                upper = prediction.p95_latency_ms
                if prediction.std_latency_ms is not None:
                    if number(prediction.std_latency_ms) is None:
                        reasons.append("invalid prediction uncertainty")
                    else:
                        upper = max(
                            upper,
                            prediction.p95_latency_ms
                            + self.config.uncertainty_multiplier
                            * prediction.std_latency_ms,
                        )
                if prediction.upper_p95_latency_ms is not None:
                    bound = number(prediction.upper_p95_latency_ms)
                    if bound is None or bound < prediction.p95_latency_ms:
                        reasons.append("invalid prediction upper bound")
                    else:
                        upper = max(upper, bound)
                if number(state.sla_threshold_ms, minimum=1e-9) is None:
                    reasons.append("SLA threshold missing")
                elif upper > state.sla_threshold_ms:
                    reasons.append("conservative predicted P95 exceeds SLA")
            if (
                self.config.arbitration == "cost_aware"
                and number(cost.total_cu) is None
            ):
                reasons.append(f"cost_unknown: {cost.reason}")
            evaluations.append(
                CandidateEvaluation(
                    action,
                    tuple(sorted(planners)),
                    feasible,
                    prediction,
                    cost,
                    upper,
                    not reasons,
                    tuple(reasons),
                )
            )
        accepted = [item for item in evaluations if item.accepted]
        if not accepted:
            return Arbitration(
                "no_recommendation",
                None,
                tuple(evaluations),
                "No candidate has established feasibility and valid SLA effectiveness evidence",
            )

        def key(item):
            if self.config.arbitration == "latency_only":
                return item.conservative_p95_ms, item.intervention.key
            return item.cost.total_cu, item.conservative_p95_ms, item.intervention.key

        winner = min(accepted, key=key)
        return Arbitration(
            "recommended",
            winner.intervention,
            tuple(evaluations),
            "Minimum cost among SLA-effective feasible actions"
            if self.config.arbitration == "cost_aware"
            else "Minimum conservative predicted latency among feasible actions",
        )
