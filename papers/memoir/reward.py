"""Short-horizon reward r_t (MEMOIR Eq. 11)."""

from __future__ import annotations

from papers.memoir.config import MemoirConfig
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.quality import quality_score, overprovision_from_util
from papers.memoir.state import extract_service_features


def compute_reward(
    observation: dict,
    action_delta: int,
    *,
    replicas_before: int,
    replicas_after: int,
    guidance: StrategicGuidance | None = None,
    target_service: str | None = None,
    config: MemoirConfig | None = None,
) -> float:
    """r = α S_sla + β S_res − γ I(i_t ≠ i_{t−1})."""
    cfg = config or MemoirConfig()
    g = guidance or StrategicGuidance()
    svc = extract_service_features(observation, target_service)
    # Violation proxy from pressure / SLA target 200ms
    violation = min(1.0, max(0.0, (svc["p95_ms"] - 200.0) / 200.0)) if svc["p95_ms"] > 0 else svc["pressure"]
    if svc["success_pct"] < 95.0:
        violation = max(violation, (100.0 - svc["success_pct"]) / 100.0)
    overprov = overprovision_from_util(svc["cpu_pct"], svc["mem_pct"], int(replicas_after))
    q = quality_score(
        violation_ratio=violation,
        overprovision=overprov,
        delta_replicas=float(replicas_after - replicas_before),
        config=cfg,
    )
    # Blend paper weights with LLM strategic priorities
    alpha = cfg.alpha_sla * (0.5 + 0.5 * g.omega_lat)
    beta = cfg.beta_res * (0.5 + 0.5 * g.omega_res)
    gamma = cfg.gamma_stab * (0.5 + 0.5 * g.omega_stab)
    scaled = 1.0 if replicas_after != replicas_before else 0.0
    # Mild alignment bonus: scale up under pressure / down when overprovisioned
    align = 0.0
    if action_delta > 0 and (svc["pressure"] > 0.55 or svc["cpu"] > 0.7):
        align = 0.15 * g.omega_lat
    elif action_delta < 0 and overprov > 0.25 and svc["pressure"] < 0.4:
        align = 0.15 * g.omega_res
    elif action_delta != 0 and svc["pressure"] < 0.3 and overprov < 0.1:
        align = -0.1
    return float(alpha * q.sla + beta * q.res - gamma * scaled + align)
