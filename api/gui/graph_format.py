"""Format graph snapshots for the GUI network view."""

from __future__ import annotations

from typing import Any

NODE_COLORS = {
    "cloud": {"background": "#2563eb", "border": "#1d4ed8", "highlight": "#3b82f6"},
    "edge": {"background": "#059669", "border": "#047857", "highlight": "#10b981"},
    "service": {"background": "#dc2626", "border": "#b91c1c", "highlight": "#ef4444"},
}

EDGE_COLORS = {
    "network_link": "#64748b",
    "placement": "#8b5cf6",
    "service_call": "#f59e0b",
}


def graph_to_vis_format(graph_dict: dict[str, Any]) -> dict[str, Any]:
    """Convert a graph snapshot dict to vis-network nodes/edges JSON."""
    nodes = []
    for node in graph_dict.get("nodes", []):
        node_type = node.get("node_type", "unknown")
        features = node.get("features") or []
        cpu_pct = round(features[0] * 100, 1) if features else 0.0
        mem_pct = round(features[1] * 100, 1) if len(features) > 1 else 0.0
        color = NODE_COLORS.get(node_type, {"background": "#64748b", "border": "#475569", "highlight": "#94a3b8"})
        size = 28 if node_type == "service" else 36
        nodes.append(
            {
                "id": node["id"],
                "label": node.get("name", node["id"]),
                "group": node_type,
                "title": (
                    f"<b>{node.get('name', node['id'])}</b><br>"
                    f"Type: {node_type}<br>"
                    f"CPU: {cpu_pct}%<br>"
                    f"Memory: {mem_pct}%"
                ),
                "color": color,
                "size": size,
                "font": {"color": "#e2e8f0", "size": 12},
            }
        )

    edges = []
    for edge in graph_dict.get("edges", []):
        edge_type = edge.get("edge_type", "link")
        edges.append(
            {
                "from": edge["source"],
                "to": edge["target"],
                "label": edge_type.replace("_", " "),
                "arrows": "to" if edge_type == "service_call" else "",
                "color": {"color": EDGE_COLORS.get(edge_type, "#64748b"), "highlight": "#94a3b8"},
                "font": {"color": "#94a3b8", "size": 10, "align": "middle"},
                "smooth": {"type": "curvedCW", "roundness": 0.15},
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "num_nodes": graph_dict.get("num_nodes", len(nodes)),
            "num_edges": graph_dict.get("num_edges", len(edges)),
            "timestamp": graph_dict.get("timestamp"),
            "cluster": graph_dict.get("metadata", {}).get("cluster"),
        },
    }
