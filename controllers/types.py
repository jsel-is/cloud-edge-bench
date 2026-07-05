"""Controller domain types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ControllerKind = Literal["baseline", "kubernetes", "rl", "external"]
ControllerStatus = Literal["available", "connected", "disconnected", "running", "failed"]
ControllerMode = Literal["stopped", "dry-run", "active"]
ObservationType = Literal["raw", "graph", "embedding"]
ScalingAction = Literal["scale_up", "scale_down", "maintain", "set_replicas"]


@dataclass
class ControllerHealth:
    connected: bool
    status: ControllerStatus
    message: str = ""
    latency_ms: float = 0.0


@dataclass
class Observation:
    experiment_id: str
    timestamp: str
    observation_type: str
    observation: dict[str, Any]
    action_space: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "timestamp": self.timestamp,
            "observation_type": self.observation_type,
            "observation": self.observation,
            "action_space": self.action_space,
        }


@dataclass
class ControllerAction:
    action: str
    target_service: str
    replicas: int | None = None
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_response(cls, data: dict[str, Any]) -> ControllerAction:
        return cls(
            action=str(data.get("action", "maintain")),
            target_service=str(data.get("target_service", "")),
            replicas=int(data["replicas"]) if data.get("replicas") is not None else None,
            confidence=float(data.get("confidence", 1.0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ValidationResult:
    valid: bool
    reason: str = ""


@dataclass
class ExecutionResult:
    accepted: bool
    service: str
    old_replicas: int
    new_replicas: int
    reason: str = ""
    k8s_response: str = ""
    dry_run: bool = False


@dataclass
class ActionRecord:
    timestamp: float
    controller: str
    service: str
    observation_type: str
    action: str
    old_replicas: int
    new_replicas: int
    accepted: bool
    rejection_reason: str
    latency_ms: float
    success_rate: float
    sla_status: str
    mode: str
    reward_preview: float | None = None

    def to_row(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "controller": self.controller,
            "service": self.service,
            "observation_type": self.observation_type,
            "action": self.action,
            "old_replicas": self.old_replicas,
            "new_replicas": self.new_replicas,
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
            "latency_ms": self.latency_ms,
            "success_rate": self.success_rate,
            "sla_status": self.sla_status,
            "mode": self.mode,
            "reward_preview": self.reward_preview if self.reward_preview is not None else "",
        }


@dataclass
class ControllerDefinition:
    id: str
    name: str
    kind: ControllerKind
    adapter: str
    observation_input: str
    supported_actions: list[str]
    default_config: dict[str, Any] = field(default_factory=dict)
