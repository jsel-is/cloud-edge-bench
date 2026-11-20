"""Active MoP control: apply replica recommendations onto the live /act return.

Only replica_up / replica_down / maintain are executable through the existing
manager Kubernetes replica executor. CPU/memory proposals stay logged only.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from papers.memoir.intervention.logger import InterventionLogger
from papers.memoir.intervention.mixture.memory import InterventionMemory
from papers.memoir.intervention.mixture.orchestrator import MixtureOrchestrator
from papers.memoir.intervention.schema import DreamerDecision, Intervention, MoPConfig
from papers.memoir.intervention.telemetry import build_state

log = logging.getLogger(__name__)

ACTION_NAMES = ("scale_down", "maintain", "scale_up")


def intervention_to_action(
    intervention: Intervention,
    *,
    replicas_before: int,
    min_replicas: int,
    max_replicas: int,
) -> dict[str, Any] | None:
    """Map a MoP intervention to a Dreamer-compatible replica action, or None."""
    kind = intervention.kind
    if kind not in {"maintain", "replica_up", "replica_down"}:
        return None
    if kind == "maintain":
        delta = 0
    elif kind == "replica_up":
        delta = int(intervention.magnitude)
    else:
        delta = -int(intervention.magnitude)
    replicas_after = int(
        max(min_replicas, min(max_replicas, replicas_before + delta))
    )
    delta = int(max(-1, min(1, replicas_after - replicas_before)))
    action_idx = delta + 1
    return {
        "action_idx": action_idx,
        "action_name": ACTION_NAMES[action_idx],
        "delta": delta,
        "replicas_after": replicas_after,
        "target_service": intervention.service,
        "intervention": intervention,
    }


class MoPActiveController:
    """Synchronous MoP evaluate → optional replica override for active mode."""

    def __init__(self, config: MoPConfig, data_dir: Path):
        if not config.enabled or config.mode != "active":
            raise ValueError("MoPActiveController requires enabled active configuration")
        self.config = config
        self.logger = InterventionLogger(data_dir / "mop" / "decisions.jsonl")
        memory = InterventionMemory(
            data_dir / "mop" / "intervention_memory.jsonl",
            config.memory_capacity,
        )
        predictor = None
        model_path = os.environ.get("CEB_MEMOIR_MOP_REPLICA_MODEL")
        if model_path:
            try:
                from papers.memoir.intervention.replica_predictor import (
                    ReplicaOutcomePredictor,
                )

                predictor = ReplicaOutcomePredictor(Path(model_path))
            except Exception:
                log.exception("active MoP replica model rejected")
        self._orchestrator = MixtureOrchestrator(
            config, memory=memory, predictor=predictor
        )

    def maybe_override(
        self,
        observation: dict,
        action_space: dict,
        *,
        experiment_id: str,
        timestamp: float,
        dreamer: DreamerDecision,
        replicas_before: int,
        min_replicas: int,
        max_replicas: int,
        hypotheses: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Evaluate MoP; return applied override dict or empty if Dreamer keeps control."""
        started = time.perf_counter()
        obs_snapshot = {
            "metadata": observation.get("metadata", {}),
            "graph": observation.get("graph", {}),
        }
        state = build_state(
            obs_snapshot,
            action_space,
            timestamp=timestamp,
            experiment_id=experiment_id,
            dreamer=dreamer,
            hypotheses=hypotheses or [],
        )
        record = self._orchestrator.evaluate(state)
        record["shadow_mode"] = False
        record["worker_processing_ms"] = (time.perf_counter() - started) * 1000

        selection = record.get("selection")
        recommendation = getattr(selection, "recommendation", None) if selection else None
        status = getattr(selection, "status", None) if selection else None
        applied = None
        if status == "shadow_recommended" and isinstance(recommendation, Intervention):
            applied = intervention_to_action(
                recommendation,
                replicas_before=replicas_before,
                min_replicas=min_replicas,
                max_replicas=max_replicas,
            )
        if applied is None:
            # Dreamer keeps short-horizon control when Decisions abstains / skips.
            record["executed_by_mop"] = False
            record["active_applied"] = False
            self.logger.write(record)
            return {}

        record["selection"] = replace(
            selection,
            shadow_mode=False,
            executed=True,
            status="active_recommended",
            reason=(
                getattr(selection, "reason", "")
                or "active MoP/Decisions recommendation applied to live controller"
            ),
        )
        record["executed_by_mop"] = True
        record["active_applied"] = True
        record["active_source"] = "decisions"
        record["active_action"] = {
            "action": applied["action_name"],
            "target_service": applied["target_service"],
            "replicas_before": replicas_before,
            "replicas_after": applied["replicas_after"],
            "delta": applied["delta"],
        }
        self.logger.write(record)
        return applied

    def close(self) -> None:
        return
