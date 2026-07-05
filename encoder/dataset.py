"""Dataset for graph snapshot sequences."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from encoder.preprocessing import snapshot_to_tensors
from graph_builder.graph_snapshot import GraphEdge, GraphNode, GraphSnapshot, NodeType
from telemetry.schemas.config import EncoderConfig, load_encoder_config


class GraphSnapshotDataset(Dataset):
    """PyTorch dataset over graph snapshots for encoder training."""

    def __init__(
        self,
        snapshots: list[GraphSnapshot],
        config: EncoderConfig | None = None,
    ) -> None:
        self.snapshots = snapshots
        self.config = config or load_encoder_config()

    def __len__(self) -> int:
        return len(self.snapshots)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return snapshot_to_tensors(self.snapshots[index], self.config)

    @classmethod
    def from_dir(cls, directory: Path) -> GraphSnapshotDataset:
        """Load snapshots from CSV graph exports."""
        from storage.csv_io import load_graph_snapshots_from_csv

        return cls(load_graph_snapshots_from_csv(directory))

    @classmethod
    def from_json_dir(cls, directory: Path) -> GraphSnapshotDataset:
        """Load snapshots from exported JSON files (legacy)."""
        import json

        snapshots: list[GraphSnapshot] = []
        for path in sorted(directory.glob("graph_*.json")):
            with path.open("r", encoding="utf-8") as handle:
                raw: dict[str, Any] = json.load(handle)
            nodes = [
                GraphNode(
                    id=n["id"],
                    node_type=NodeType(n["node_type"]),
                    name=n["name"],
                    features=n.get("features", []),
                    metadata=n.get("metadata", {}),
                )
                for n in raw.get("nodes", [])
            ]
            edges = [
                GraphEdge(
                    source=e["source"],
                    target=e["target"],
                    edge_type=e["edge_type"],
                    features=e.get("features", []),
                    metadata=e.get("metadata", {}),
                )
                for e in raw.get("edges", [])
            ]
            snapshots.append(
                GraphSnapshot(
                    timestamp=raw["timestamp"],
                    nodes=nodes,
                    edges=edges,
                    global_features=raw.get("global_features", []),
                    metadata=raw.get("metadata", {}),
                )
            )
        return cls(snapshots)
