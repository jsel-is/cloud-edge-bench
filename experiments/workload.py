"""Workload generation — real HTTP traffic for experiment scenarios."""

from __future__ import annotations

from typing import Any

from traffic.generator import RealTrafficGenerator
from telemetry.schemas.config import WorkloadConfig, load_workloads

WorkloadGenerator = RealTrafficGenerator


async def run_traffic_profile(
    profile_name: str,
    params: dict[str, Any] | None = None,
    duration: int = 600,
    services: list[str] | None = None,
    config: WorkloadConfig | None = None,
) -> dict[str, Any]:
    generator = RealTrafficGenerator(config=config or load_workloads())
    return await generator.run_profile(profile_name, params, duration, services=services)
