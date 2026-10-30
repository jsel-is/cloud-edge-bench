"""Orchestration quality score z_t (MEMOIR Eqs. 3–6)."""

from __future__ import annotations

from dataclasses import dataclass

from papers.memoir.config import MemoirConfig


@dataclass(frozen=True)
class QualityBreakdown:
    sla: float
    res: float
    stab: float
    z: float


def sla_score(violation_ratio: float, vmax: float = 1.0) -> float:
    """S_sla(t) = 1 - V_t / V_max (Eq. 4)."""
    vmax = max(vmax, 1e-6)
    return float(max(0.0, min(1.0, 1.0 - violation_ratio / vmax)))


def resource_score(overprovision: float, umax: float = 1.0) -> float:
    """S_res(t) = 1 - U_t / U_max (Eq. 5)."""
    umax = max(umax, 1e-6)
    return float(max(0.0, min(1.0, 1.0 - overprovision / umax)))


def stability_score(delta_replicas: float, delta_imax: float = 5.0) -> float:
    """S_stab(t) = 1 - Δi_t / Δi_max (Eq. 6)."""
    delta_imax = max(delta_imax, 1e-6)
    return float(max(0.0, min(1.0, 1.0 - abs(delta_replicas) / delta_imax)))


def quality_score(
    *,
    violation_ratio: float,
    overprovision: float,
    delta_replicas: float,
    config: MemoirConfig | None = None,
) -> QualityBreakdown:
    """Compute z_t = λ_sla S_sla + λ_res S_res + λ_stab S_stab (Eq. 3)."""
    cfg = config or MemoirConfig()
    s_sla = sla_score(violation_ratio, cfg.vmax)
    s_res = resource_score(overprovision, cfg.umax)
    s_stab = stability_score(delta_replicas, cfg.delta_imax)
    z = cfg.lambda_sla * s_sla + cfg.lambda_res * s_res + cfg.lambda_stab * s_stab
    return QualityBreakdown(sla=s_sla, res=s_res, stab=s_stab, z=float(z))


def overprovision_from_util(cpu_pct: float, mem_pct: float, replicas: int, target_util: float = 70.0) -> float:
    """Heuristic overprovisioning: many replicas with low util → high U_t."""
    util = max(cpu_pct, mem_pct) / 100.0
    target = max(target_util, 1.0) / 100.0
    if replicas <= 1:
        return max(0.0, target - util)
    # Excess replicas relative to needed capacity
    needed = max(1.0, util / target)
    return float(max(0.0, min(1.0, (replicas - needed) / max(replicas, 1))))
