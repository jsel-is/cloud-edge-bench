"""Random baseline controller for testing."""

from __future__ import annotations

import random
import time
from typing import Any

from controllers.types import ControllerAction, ControllerHealth, Observation


class RandomControllerAdapter:
    name = "Random Baseline"
    controller_type = "baseline"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._connected = False

    def connect(self) -> bool:
        self._connected = True
        return True

    def health(self) -> ControllerHealth:
        return ControllerHealth(connected=True, status="connected", message="Random baseline ready")

    def act(self, observation: Observation) -> ControllerAction:
        services = list(observation.action_space.get("target_services") or ["frontend"])
        target = random.choice(services)
        action = random.choice(["scale_up", "scale_down", "maintain", "set_replicas"])
        min_r = int(observation.action_space.get("min_replicas", 1))
        max_r = int(observation.action_space.get("max_replicas", 10))
        replicas = random.randint(min_r, max_r) if action == "set_replicas" else None
        return ControllerAction(action=action, target_service=target, replicas=replicas, confidence=0.5)

    def shutdown(self) -> None:
        self._connected = False
