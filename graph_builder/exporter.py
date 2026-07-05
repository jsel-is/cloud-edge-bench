"""Export graph snapshots to persistent formats."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from graph_builder.graph_snapshot import GraphSnapshot
from common.logging import get_logger
from storage.csv_io import write_graph_csv

logger = get_logger(__name__)


def snapshot_to_dict(snapshot: GraphSnapshot) -> dict[str, Any]:
    """Serialize a graph snapshot to a dictionary."""
    return snapshot.to_dict()


def export_snapshot_json(snapshot: GraphSnapshot, path: Path) -> Path:
    """Write graph snapshot to JSON file (legacy)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(snapshot_to_dict(snapshot), handle, indent=2)
    logger.info("graph_snapshot_exported_json", path=str(path))
    return path


def export_snapshot_csv(snapshot: GraphSnapshot, output_dir: Path) -> Path:
    """Write graph snapshot as nodes/edges CSV pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes_path, _ = write_graph_csv(output_dir, snapshot)
    logger.info("graph_snapshot_exported_csv", path=str(nodes_path))
    return nodes_path


def export_snapshot(snapshot: GraphSnapshot, output_dir: Path, prefix: str = "graph") -> Path:
    """Export snapshot with timestamped CSV files."""
    _ = prefix
    return export_snapshot_csv(snapshot, output_dir)


def export_batch(snapshots: list[GraphSnapshot], output_dir: Path) -> list[Path]:
    """Export multiple snapshots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for snapshot in snapshots:
        paths.append(export_snapshot(snapshot, output_dir))
    return paths
