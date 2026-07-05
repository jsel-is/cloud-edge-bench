"""Graph snapshot to tensor preprocessing for the encoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from graph_builder.graph_snapshot import GraphSnapshot
from telemetry.schemas.config import EncoderConfig, load_encoder_config


def snapshot_to_tensors(
    snapshot: GraphSnapshot,
    config: EncoderConfig | None = None,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Convert a GraphSnapshot into encoder input tensors."""
    cfg = config or load_encoder_config()

    node_features = torch.tensor(
        [n.features for n in snapshot.nodes], dtype=torch.float32, device=device
    ).unsqueeze(0)

    type_map = {"cloud": 0, "edge": 1, "service": 2}
    node_types = torch.tensor(
        [type_map.get(n.node_type.value, 0) for n in snapshot.nodes],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    node_index = snapshot.node_index()
    edge_src, edge_dst, edge_feats = [], [], []
    for edge in snapshot.edges:
        if edge.source in node_index and edge.target in node_index:
            edge_src.append(node_index[edge.source])
            edge_dst.append(node_index[edge.target])
            edge_feats.append(edge.features)

    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long, device=device)
        edge_features = torch.tensor(edge_feats, dtype=torch.float32, device=device)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
        edge_features = torch.zeros(0, cfg.edge_input_dim, device=device)

    if edge_features.size(0) > 0:
        edge_features = F.pad(
            edge_features,
            (0, max(0, cfg.edge_input_dim - edge_features.size(-1))),
        )[:, : cfg.edge_input_dim]
    else:
        edge_features = torch.zeros(0, cfg.edge_input_dim, device=device)

    num_nodes = len(snapshot.nodes)
    mask = torch.ones(1, num_nodes, dtype=torch.bool, device=device)

    return {
        "node_features": node_features,
        "node_types": node_types,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "mask": mask,
    }
