"""Side-effect-free proposal interface: no planner has an executor or controller."""

from typing import Protocol

from ..schema import InterventionState, Proposal


class Planner(Protocol):
    planner_id: str

    def propose(self, state: InterventionState) -> list[Proposal]: ...
