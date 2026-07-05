"""Controller plugin protocol."""

from __future__ import annotations

from typing import Any, Protocol

from controllers.types import ControllerAction, ControllerHealth, Observation


class ControllerPlugin(Protocol):
    name: str
    controller_type: str

    def connect(self) -> bool:
        ...

    def health(self) -> ControllerHealth:
        ...

    def act(self, observation: Observation) -> ControllerAction:
        ...

    def shutdown(self) -> None:
        ...


def adapter_type_name(adapter: str) -> str:
    mapping = {
        "hpa": "kubernetes",
        "vpa": "kubernetes",
        "external_http": "external",
        "random": "baseline",
        "threshold": "baseline",
    }
    return mapping.get(adapter, "external")
