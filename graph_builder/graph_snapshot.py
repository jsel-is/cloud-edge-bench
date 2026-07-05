"""Graph data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeType(str, Enum):
    CLOUD = "cloud"
    EDGE = "edge"
    SERVICE = "service"


@dataclass
class GraphNode:
    id: str
    node_type: NodeType
    name: str
    features: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "node_type": self.node_type.value,
            "name": self.name,
            "features": self.features,
            "metadata": self.metadata,
        }


@dataclass
class GraphEdge:
    source: str
    target: str
    edge_type: str
    features: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type,
            "features": self.features,
            "metadata": self.metadata,
        }


@dataclass
class GraphSnapshot:
    timestamp: float
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    global_features: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "global_features": self.global_features,
            "metadata": self.metadata,
        }

    def node_index(self) -> dict[str, int]:
        return {node.id: idx for idx, node in enumerate(self.nodes)}


class SystemGraph:
    """Wrapper around graph snapshot with utility methods."""

    def __init__(self, snapshot: GraphSnapshot) -> None:
        self.snapshot = snapshot

    @property
    def nodes(self) -> list[GraphNode]:
        return self.snapshot.nodes

    @property
    def edges(self) -> list[GraphEdge]:
        return self.snapshot.edges

    def to_dict(self) -> dict[str, Any]:
        return self.snapshot.to_dict()
