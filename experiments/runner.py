"""End-to-end experiment runner."""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any

from telemetry.schemas.config import ExperimentScenario, load_experiments, load_topology
from chaos.chaos_mesh.controller import ChaosController
from experiments.workload import WorkloadGenerator
from graph_builder.topology import GraphBuilder
from common.logging import configure_logging, get_logger
from storage.manager import StorageManager
from storage.experiment_runtime import set_experiment_runtime
from storage.metrics import extract_experiment_sample
from telemetry.collectors.collector import TelemetryCollector
from telemetry.collectors.workload_view import ClusterWorkloadInspector

logger = get_logger(__name__)

EXPERIMENT_ALIASES = {
    "normal_operation": "normal",
    "disaster_scenario": "disaster",
}


class ExperimentRunner:
    """Run predefined experiment scenarios end-to-end."""

    def __init__(self) -> None:
        self.experiments = load_experiments()
        self.topology = load_topology()
        self.collector = TelemetryCollector()
        self.graph_builder = GraphBuilder(self.topology)
        self.storage = StorageManager()
        self.workload = WorkloadGenerator()
        self.workload_inspector = ClusterWorkloadInspector(namespace=self.topology.namespace)
        self.chaos = ChaosController(self.topology.namespace)
        self._cancel_requested = False

    def request_stop(self) -> None:
        """Signal the active experiment loop to stop after the current sample."""
        self._cancel_requested = True
        self.workload.stop()

    def clear_stop(self) -> None:
        self._cancel_requested = False

    async def _interruptible_sleep(self, seconds: float) -> bool:
        """Sleep in short slices; return True when stop was requested."""
        if seconds <= 0:
            return self._cancel_requested
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self._cancel_requested:
                return True
            await asyncio.sleep(min(0.5, deadline - time.time()))
        return self._cancel_requested

    def list_experiments(self) -> dict[str, ExperimentScenario]:
        """Return all available experiment scenarios."""
        return self.experiments.experiments

    async def run(self, experiment_id: str) -> dict[str, Any]:
        """Run a single experiment scenario end-to-end."""
        experiment_id = EXPERIMENT_ALIASES.get(experiment_id, experiment_id)
        if experiment_id not in self.experiments.experiments:
            raise ValueError(f"Unknown experiment: {experiment_id}")

        scenario = self.experiments.experiments[experiment_id]
        defaults = self.experiments.defaults
        duration = scenario.duration_seconds or defaults.get("duration_seconds", 600)
        warmup = scenario.warmup_seconds or defaults.get("warmup_seconds", 60)
        interval = scenario.sample_interval_seconds or defaults.get("sample_interval_seconds", 5)

        logger.info(
            "experiment_starting",
            id=experiment_id,
            name=scenario.name,
            duration=duration,
        )

        self.clear_stop()
        set_experiment_runtime(experiment_id, "running", base_dir=self.storage.base_dir)
        self.storage.begin_experiment_metrics(experiment_id)
        start_time = time.time()
        samples: list[dict[str, Any]] = []
        chaos_task = None
        cancelled = False

        if scenario.chaos:
            chaos_task = asyncio.create_task(self.chaos.execute_scenario(scenario))

        workload_task = asyncio.create_task(
            self.workload.run_profile(
                scenario.workload_profile,
                scenario.workload_params,
                duration,
                services=scenario.services or ["online-boutique"],
            )
        )

        if await self._interruptible_sleep(warmup):
            cancelled = True
            logger.info("experiment_stop_requested", id=experiment_id, phase="warmup")

        while not cancelled and (time.time() - start_time) < duration:
            if self._cancel_requested:
                cancelled = True
                logger.info("experiment_stop_requested", id=experiment_id)
                break

            ts = time.time()
            telemetry = await self.collector.collect_all()
            if self._cancel_requested:
                cancelled = True
                logger.info("experiment_stop_requested", id=experiment_id, phase="collect")
                break

            workloads = await self.workload_inspector.get_workload_snapshot()
            graph = self.graph_builder.build_from_telemetry(telemetry)
            graph_dict = graph.snapshot.to_dict()

            request_latencies_ms = self.workload.consume_latency_samples()
            sample = extract_experiment_sample(
                ts,
                telemetry,
                workloads,
                graph_dict,
                request_latencies_ms=request_latencies_ms,
            )
            self.storage.append_experiment_metrics(experiment_id, sample)
            samples.append(sample["sample_summary"])

            if await self._interruptible_sleep(interval):
                cancelled = True
                logger.info("experiment_stop_requested", id=experiment_id, phase="interval")
                break

        self.workload.stop()
        if cancelled and not workload_task.done():
            workload_task.cancel()
            try:
                workload_summary = await workload_task
            except asyncio.CancelledError:
                workload_summary = {"stopped": True, "requests_total": 0}
        else:
            workload_summary = await workload_task

        chaos_applied: list[str] = []
        if chaos_task:
            if cancelled and not chaos_task.done():
                chaos_task.cancel()
                try:
                    await chaos_task
                except asyncio.CancelledError:
                    pass
            else:
                chaos_applied = await chaos_task

        elapsed = time.time() - start_time
        summary = {
            "experiment_id": experiment_id,
            "name": scenario.name,
            "description": scenario.description,
            "duration_seconds": elapsed,
            "samples_collected": len(samples),
            "workload_summary": workload_summary,
            "chaos_applied": chaos_applied,
            "services": scenario.services,
            "network_profile": scenario.network_profile,
            "samples": samples,
            "stopped": cancelled,
        }
        self.storage.save_experiment_summary(experiment_id, summary)
        logger.info(
            "experiment_completed" if not cancelled else "experiment_stopped",
            id=experiment_id,
            samples=len(samples),
            elapsed=round(elapsed, 1),
        )
        set_experiment_runtime(
            experiment_id,
            "stopped" if cancelled else "completed",
            base_dir=self.storage.base_dir,
        )
        return summary

    async def run_all(self) -> list[dict[str, Any]]:
        """Run all predefined experiments sequentially."""
        results = []
        for exp_id in self.experiments.experiments:
            result = await self.run(exp_id)
            results.append(result)
        return results


def main() -> None:
    """CLI entry point for experiment runner."""
    parser = argparse.ArgumentParser(description="Cloud-Edge Benchmark Experiment Runner")
    parser.add_argument("--experiment", "-e", type=str, help="Experiment ID to run")
    parser.add_argument("--all", action="store_true", help="Run all experiments")
    parser.add_argument("--list", action="store_true", help="List available experiments")
    args = parser.parse_args()

    configure_logging()
    runner = ExperimentRunner()

    if args.list:
        for exp_id, scenario in runner.list_experiments().items():
            print(f"  {exp_id}: {scenario.name} - {scenario.description}")
        return

    if args.all:
        results = asyncio.run(runner.run_all())
        print(f"Completed {len(results)} experiments")
        return

    if args.experiment:
        result = asyncio.run(runner.run(args.experiment))
        print(f"Experiment '{result['name']}' completed with {result['samples_collected']} samples")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
