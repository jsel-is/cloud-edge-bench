"""Counterfactual interface; production defaults intentionally predict nothing."""

from dataclasses import dataclass
from typing import Protocol

from .schema import Intervention, InterventionState


@dataclass(frozen=True)
class Prediction:
    available: bool = False
    p95_latency_ms: float | None = None
    std_latency_ms: float | None = None
    upper_p95_latency_ms: float | None = None  # model-supplied calibrated bound
    predicted_at: float | None = None
    metric: str = "end_to_end_p95_ms"
    reason: str = "counterfactual model unavailable"


class OutcomePredictor(Protocol):
    version: str
    trained: bool

    def predict(
        self, state: InterventionState, intervention: Intervention
    ) -> Prediction: ...


class UnavailablePredictor:
    version = "unavailable-v1"
    trained = False

    def predict(
        self, state: InterventionState, intervention: Intervention
    ) -> Prediction:
        return Prediction()
