"""Infrastructure / service state feature builders (MEMOIR Eqs. 1, 8)."""

from __future__ import annotations

from typing import Any

import numpy as np

from papers.memoir.dreamer import build_observation
from papers.memoir.guidance import StrategicGuidance


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _service_row(observation: dict[str, Any], target: str | None) -> dict[str, Any]:
    metadata = observation.get("metadata") or {}
    for row in metadata.get("services") or []:
        if isinstance(row, dict) and str(row.get("name") or "") == target:
            return row
    return {}


def extract_service_features(observation: dict[str, Any], target_service: str | None) -> dict[str, float]:
    """Build per-service reactive features x^s_t (Eq. 1 core terms)."""
    row = _service_row(observation, target_service)
    metadata = observation.get("metadata") or {}
    cpu = _safe_float(row.get("cpu_pct"), _safe_float(metadata.get("cpu_pct")))
    mem = _safe_float(row.get("memory_pct"), _safe_float(metadata.get("memory_pct")))
    replicas = _safe_float(row.get("running_pods"), _safe_float(metadata.get("current_replicas"), 1.0))
    latency = _safe_float(row.get("latency_ms"))
    sla = metadata.get("sla") or {}
    p95 = _safe_float(sla.get("p95_latency_ms"), latency)
    success = _safe_float(sla.get("success_rate_pct"), 100.0)
    # Pressure q_t: latency + error pressure in [0, 1]
    pressure = min(1.0, max(0.0, (p95 / 200.0) * 0.7 + max(0.0, (100.0 - success) / 100.0) * 0.3))
    return {
        "cpu": min(1.0, cpu / 100.0),
        "mem": min(1.0, mem / 100.0),
        "replicas": replicas,
        "pressure": pressure,
        "p95_ms": p95,
        "success_pct": success,
        "cpu_pct": cpu,
        "mem_pct": mem,
    }


def extract_node_features(observation: dict[str, Any], max_nodes: int = 6) -> tuple[list[float], list[float]]:
    """Node CPU / memory utilization vectors u^{(n)}, v^{(n)}."""
    metadata = observation.get("metadata") or {}
    nodes = metadata.get("nodes") or []
    cpu: list[float] = []
    mem: list[float] = []
    for node in nodes[:max_nodes]:
        if not isinstance(node, dict):
            continue
        # Prefer utilization percentages; fall back to used/capacity
        if "cpu_pct" in node or "utilization" in node:
            cpu.append(min(1.0, _safe_float(node.get("cpu_pct", node.get("utilization"))) / 100.0))
            mem.append(min(1.0, _safe_float(node.get("memory_pct", node.get("mem_pct"))) / 100.0))
        else:
            cap_c = max(_safe_float(node.get("cpu_capacity"), 100.0), 1.0)
            cap_m = max(_safe_float(node.get("mem_capacity"), 100.0), 1.0)
            cpu.append(min(1.0, _safe_float(node.get("cpu_used")) / cap_c))
            mem.append(min(1.0, _safe_float(node.get("mem_used")) / cap_m))
    while len(cpu) < max_nodes:
        cpu.append(0.0)
        mem.append(0.0)
    return cpu[:max_nodes], mem[:max_nodes]


def build_telemetry(
    observation: dict[str, Any],
    target_service: str | None,
    *,
    max_nodes: int = 6,
    replica_norm: float | None = None,
) -> np.ndarray:
    """Infrastructure telemetry vector x_t (service + node features)."""
    svc = extract_service_features(observation, target_service)
    cpu_nodes, mem_nodes = extract_node_features(observation, max_nodes=max_nodes)
    norm = max(float(replica_norm or 1.0), 1.0)
    return np.asarray(
        [
            svc["cpu"],
            svc["mem"],
            svc["replicas"] / norm,
            svc["pressure"],
            *cpu_nodes,
            *mem_nodes,
        ],
        dtype=np.float32,
    )


def build_controller_state(
    observation: dict[str, Any],
    target_service: str | None,
    guidance: StrategicGuidance,
    *,
    max_nodes: int = 6,
) -> np.ndarray:
    """Full short-horizon observation o_t = [x_t, g_k] (Eq. 8)."""
    telemetry = build_telemetry(
        observation,
        target_service,
        max_nodes=max_nodes,
        replica_norm=float(guidance.imax),
    )
    return build_observation(telemetry, np.asarray(guidance.as_vector(), dtype=np.float32))


def build_memory_embedding(
    observation: dict[str, Any],
    target_service: str | None,
    *,
    dim: int = 32,
) -> np.ndarray:
    """Compact embedding of infrastructure state for FAISS retrieval."""
    svc = extract_service_features(observation, target_service)
    cpu_nodes, mem_nodes = extract_node_features(observation, max_nodes=6)
    vec = np.asarray(
        [
            svc["cpu"],
            svc["mem"],
            min(1.0, svc["replicas"] / 10.0),
            svc["pressure"],
            min(1.0, svc["p95_ms"] / 500.0),
            svc["success_pct"] / 100.0,
            *cpu_nodes,
            *mem_nodes,
        ],
        dtype=np.float32,
    )
    if vec.shape[0] < dim:
        vec = np.pad(vec, (0, dim - vec.shape[0]))
    return vec[:dim]


def build_cognitive_context(
    observation: dict[str, Any],
    target_service: str | None,
    retrieved: list[Any],
    *,
    objectives: str = "Minimize SLA violations while avoiding overprovisioning.",
) -> dict[str, Any]:
    """Semantic context C_t for the LLM supervisory layer."""
    svc = extract_service_features(observation, target_service)
    metadata = observation.get("metadata") or {}
    experiment = metadata.get("experiment") or {}
    experiences = []
    for item in retrieved:
        experiences.append(
            {
                "action": int(getattr(item, "action", 0)),
                "quality": float(getattr(item, "quality", 0.0)),
                "metadata": getattr(item, "metadata", {}),
            }
        )
    return {
        "target_service": target_service,
        "service": svc,
        "experiment": experiment,
        "sla": metadata.get("sla") or {},
        "objectives": objectives,
        "retrieved_experiences": experiences,
        "anomaly_narrative": _anomaly_narrative(svc, experiment),
    }


def _anomaly_narrative(svc: dict[str, float], experiment: dict[str, Any]) -> str:
    bits: list[str] = []
    exp_id = experiment.get("id") or experiment.get("experiment_id")
    if exp_id:
        bits.append(f"Active experiment context: {exp_id}.")
    if svc["pressure"] > 0.6:
        bits.append("Elevated service pressure / latency risk.")
    if svc["cpu"] > 0.8 or svc["mem"] > 0.8:
        bits.append("High resource utilization on target service.")
    if svc["cpu"] < 0.25 and svc["mem"] < 0.25 and svc["replicas"] > 1:
        bits.append("Likely over-provisioned under low load.")
    if not bits:
        bits.append("Infrastructure operating within nominal bounds.")
    return " ".join(bits)
