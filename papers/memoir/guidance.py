"""Strategic guidance vector g_t produced by the LLM supervisory layer."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class StrategicGuidance:
    """Long-horizon orchestration guidance (paper Sec. III-B / Eq. 8).

    Attributes:
        imin: Adaptive lower replica bound.
        imax: Adaptive upper replica bound.
        omega_lat: Priority weight for latency / SLA preservation.
        omega_res: Priority weight for resource efficiency.
        omega_stab: Priority weight for scaling stability.
        rationale: Short natural-language justification from the LLM.
        source: ``llm`` | ``fallback`` | ``default``.
    """

    imin: int = 1
    imax: int = 5
    omega_lat: float = 0.45
    omega_res: float = 0.35
    omega_stab: float = 0.20
    rationale: str = ""
    source: str = "default"

    def clip_replicas(self, replicas: int) -> int:
        return int(max(self.imin, min(self.imax, replicas)))

    def as_vector(self) -> list[float]:
        return [
            float(self.imin),
            float(self.imax),
            float(self.omega_lat),
            float(self.omega_res),
            float(self.omega_stab),
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, default_imax: int = 5) -> StrategicGuidance:
        if not data:
            return cls(imax=default_imax)
        imin = max(1, int(data.get("imin", 1)))
        imax = max(imin, int(data.get("imax", default_imax)))
        raw_weights = [
            float(data.get("omega_lat", data.get("ω_lat", 0.45))),
            float(data.get("omega_res", data.get("ω_res", 0.35))),
            float(data.get("omega_stab", data.get("ω_stab", 0.20))),
        ]
        weights = [
            min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0
            for value in raw_weights
        ]
        total = sum(weights)
        if total <= 1e-8:
            weights = [0.45, 0.35, 0.20]
        else:
            weights = [value / total for value in weights]
        return cls(
            imin=imin,
            imax=imax,
            omega_lat=weights[0],
            omega_res=weights[1],
            omega_stab=weights[2],
            rationale=str(data.get("rationale", "")),
            source=str(data.get("source", "llm")),
        )
