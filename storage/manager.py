"""Persistent storage for experiment data (CSV-first)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from encoder.model import EncoderOutput
from graph_builder.graph_snapshot import GraphSnapshot
from common.logging import get_logger
from storage.csv_io import (
    append_experiment_metrics_csv,
    init_experiment_metrics_csv,
    load_embeddings_from_csv,
    load_experiment_summary_from_csv,
    load_graph_snapshots_from_csv,
    load_metric_csv,
    write_embedding_csv,
    write_experiment_summary_csv,
    write_graph_csv,
    write_telemetry_csv,
)
from telemetry.schemas.config import get_settings

logger = get_logger(__name__)


class StorageManager:
    """Store experiment metrics, telemetry, and graph snapshots as CSV."""

    def __init__(self, base_dir: Path | None = None) -> None:
        settings = get_settings()
        self.base_dir = base_dir or settings.data_dir
        self.telemetry_dir = self.base_dir / "logs" / "telemetry"
        self.graphs_dir = self.base_dir / "snapshots"
        self.embeddings_dir = self.base_dir / "embeddings"
        self.experiments_dir = self.base_dir / "logs" / "experiments"
        for directory in (
            self.telemetry_dir,
            self.graphs_dir,
            self.embeddings_dir,
            self.experiments_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def experiment_metrics_dir(self, experiment_id: str) -> Path:
        path = self.experiments_dir / experiment_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def begin_experiment_metrics(self, experiment_id: str) -> Path:
        """Initialize metric CSV files for a new experiment run."""
        path = self.experiment_metrics_dir(experiment_id)
        init_experiment_metrics_csv(path)
        logger.info("experiment_metrics_initialized", experiment_id=experiment_id, path=str(path))
        return path

    def append_experiment_metrics(self, experiment_id: str, sample: dict[str, Any]) -> None:
        """Append one sample of node/replica/latency/success metrics."""
        append_experiment_metrics_csv(self.experiment_metrics_dir(experiment_id), sample)

    def load_experiment_metrics(self, experiment_id: str) -> dict[str, list[dict[str, str]]]:
        """Load all metric CSV files for an experiment."""
        directory = self.experiment_metrics_dir(experiment_id)
        return {
            "node_utilization": load_metric_csv(directory, "node_utilization.csv"),
            "replica_utilization": load_metric_csv(directory, "replica_utilization.csv"),
            "latency": load_metric_csv(directory, "latency.csv"),
            "service_latency": load_metric_csv(directory, "service_latency.csv"),
            "success_rate": load_metric_csv(directory, "success_rate.csv"),
        }

    def save_telemetry(self, data: dict[str, Any], experiment_id: str = "default") -> Path:
        """Save raw telemetry as flattened CSV."""
        path = self.telemetry_dir / experiment_id
        path.mkdir(parents=True, exist_ok=True)
        filename = path / f"telemetry_{int(time.time() * 1000)}.csv"
        write_telemetry_csv(filename, data)
        logger.debug("telemetry_saved_csv", path=str(filename))
        return filename

    def save_graph(self, snapshot: GraphSnapshot, experiment_id: str = "default") -> Path:
        """Save graph snapshot as nodes/edges CSV pair."""
        path = self.graphs_dir / experiment_id
        path.mkdir(parents=True, exist_ok=True)
        nodes_path, edges_path = write_graph_csv(path, snapshot)
        logger.debug("graph_saved_csv", nodes=str(nodes_path), edges=str(edges_path))
        return nodes_path

    def save_embedding(
        self,
        output: EncoderOutput,
        experiment_id: str = "default",
    ) -> Path:
        """Save embedding as wide-format CSV."""
        path = self.embeddings_dir / experiment_id
        path.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        csv_path = path / f"embedding_{ts}.csv"
        write_embedding_csv(csv_path, output, timestamp=time.time())
        logger.debug("embedding_saved_csv", path=str(csv_path))
        return csv_path

    def save_experiment_summary(self, experiment_id: str, summary: dict[str, Any]) -> Path:
        """Save experiment run summary as CSV."""
        meta_path, samples_path = write_experiment_summary_csv(
            self.experiment_metrics_dir(experiment_id),
            summary,
        )
        logger.debug("summary_saved_csv", meta=str(meta_path), samples=str(samples_path))
        return meta_path

    def list_experiments(self) -> list[str]:
        """List all experiment IDs with stored data."""
        ids: set[str] = set()
        for directory in (self.telemetry_dir, self.graphs_dir, self.embeddings_dir, self.experiments_dir):
            if directory.exists():
                for child in directory.iterdir():
                    if child.is_dir():
                        ids.add(child.name)
        return sorted(ids)

    def load_embeddings(self, experiment_id: str) -> list[dict[str, Any]]:
        """Load all embeddings for an experiment from CSV."""
        path = self.embeddings_dir / experiment_id
        if not path.exists():
            return []
        return load_embeddings_from_csv(path)

    def load_graph_snapshots(self, experiment_id: str) -> list[GraphSnapshot]:
        """Load all graph snapshots for an experiment from CSV."""
        path = self.graphs_dir / experiment_id
        if not path.exists():
            return []
        return load_graph_snapshots_from_csv(path)

    def load_experiment_summary(self, experiment_id: str) -> dict[str, Any] | None:
        """Load experiment run summary from CSV."""
        path = self.experiment_metrics_dir(experiment_id)
        if not path.exists():
            return None
        return load_experiment_summary_from_csv(path)
