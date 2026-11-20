"""Configurable, unit-explicit intervention construction."""

from .schema import Intervention, MoPConfig


def candidate(
    kind: str, service: str, config: MoPConfig, *, allocation: str = "request"
) -> Intervention:
    if kind == "maintain":
        return Intervention(kind, service)
    if kind.startswith("replica"):
        return Intervention(kind, service, config.replica_step)
    step = (
        config.cpu_step_millicores if kind.startswith("cpu") else config.memory_step_mib
    )
    return Intervention(kind, service, step, allocation)
