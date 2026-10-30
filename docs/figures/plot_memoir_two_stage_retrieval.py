#!/usr/bin/env python3
"""IEEE-ready visualization of MEMOIR's two-stage memory retrieval.

The graph shows a held-out query and its local memory neighborhood. Stored
experiences are connected only when their normalized infrastructure-state
embeddings exceed a fixed cosine-similarity threshold. The similarity-stage
2K candidate pool and the final quality-ranked K experiences are highlighted
with distinct marker shapes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from papers.memoir.eval_runner import SimState, observation_from_state
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.state import build_memory_embedding

ROOT = Path("storage/logs/agents/memoir/ablation_500ep_h3_new_ce_20261014")
MEMORY_PATH = ROOT / "memoir" / "memory.json"
QUERY_PATH = ROOT / "no_memory" / "step_metrics.csv"
STEM = Path("docs/figures/memoir_two_stage_retrieval_ieee")

K = 5
LOCAL_NEIGHBORHOOD = 30
EDGE_THRESHOLD = 0.9995
QUERY_ROW_INDEX = 18698
SEED = 42


def _ieee_style() -> dict[str, object]:
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 6.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }


def _query_embedding(row: pd.Series, dim: int) -> np.ndarray:
    state = SimState(
        replicas=int(row["replicas"]),
        demand=float(row["demand"]),
        cpu_pct=float(row["cpu_pct"]),
        mem_pct=float(row["mem_pct"]),
        p95_ms=float(row["p95_ms"]),
        success_pct=float(row["success_pct"]),
    )
    observation = observation_from_state(
        state, str(row["scenario"]), int(row["episode"])
    )
    vector = build_memory_embedding(observation, "frontend", dim=dim)
    return vector / (float(np.linalg.norm(vector)) + 1e-8)


def build_graph() -> tuple[nx.Graph, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    memory = OrchestrationMemory()
    memory.load(MEMORY_PATH)
    vectors = np.asarray([item.state for item in memory.items], dtype=np.float32)
    qualities = np.asarray([item.quality for item in memory.items], dtype=float)

    steps = pd.read_csv(QUERY_PATH)
    query_row = steps.loc[QUERY_ROW_INDEX]
    query = _query_embedding(query_row, memory.dim)
    query_similarities = vectors @ query

    local_indices = np.argsort(-query_similarities)[:LOCAL_NEIGHBORHOOD]
    candidates = np.argsort(-query_similarities)[: 2 * K]
    selected = candidates[
        np.argsort(-qualities[candidates], kind="stable")[:K]
    ]
    candidate_set = set(int(index) for index in candidates)
    selected_set = set(int(index) for index in selected)

    graph = nx.Graph()
    graph.add_node("q", role="query")
    for local_rank, memory_index in enumerate(local_indices, start=1):
        item = memory.items[int(memory_index)]
        role = (
            "selected"
            if int(memory_index) in selected_set
            else "candidate"
            if int(memory_index) in candidate_set
            else "neighbor"
        )
        graph.add_node(
            int(memory_index),
            role=role,
            local_rank=local_rank,
            quality=float(item.quality),
            action=int(item.action),
            query_similarity=float(query_similarities[memory_index]),
        )

    local_vectors = vectors[local_indices]
    pairwise = local_vectors @ local_vectors.T
    for left in range(len(local_indices)):
        for right in range(left + 1, len(local_indices)):
            similarity = float(pairwise[left, right])
            if similarity >= EDGE_THRESHOLD:
                graph.add_edge(
                    int(local_indices[left]),
                    int(local_indices[right]),
                    similarity=similarity,
                    edge_type="memory",
                )

    for memory_index in candidates:
        graph.add_edge(
            "q",
            int(memory_index),
            similarity=float(query_similarities[memory_index]),
            edge_type="query",
        )

    node_rows = []
    for node, data in graph.nodes(data=True):
        if node == "q":
            continue
        node_rows.append({"memory_index": node, **data})
    edge_rows = [
        {"source": left, "target": right, **data}
        for left, right, data in graph.edges(data=True)
    ]
    metadata: dict[str, object] = {
        "query_row_index": QUERY_ROW_INDEX,
        "scenario": str(query_row["scenario"]),
        "episode": int(query_row["episode"]),
        "k": K,
        "candidate_pool_size": 2 * K,
        "local_neighborhood_size": LOCAL_NEIGHBORHOOD,
        "edge_threshold": EDGE_THRESHOLD,
        "memory_edges": sum(
            data["edge_type"] == "memory"
            for _, _, data in graph.edges(data=True)
        ),
        "candidate_mean_similarity": float(
            np.mean(query_similarities[candidates])
        ),
        "selected_mean_similarity": float(np.mean(query_similarities[selected])),
        "candidate_mean_quality": float(np.mean(qualities[candidates])),
        "selected_mean_quality": float(np.mean(qualities[selected])),
        "similarity_top_k_overlap": len(
            set(int(index) for index in candidates[:K]) & selected_set
        ),
    }
    return (
        graph,
        pd.DataFrame(node_rows),
        pd.DataFrame(edge_rows),
        metadata,
    )


def plot(graph: nx.Graph) -> None:
    memory_nodes = [node for node in graph if node != "q"]
    positions = nx.spring_layout(
        graph,
        weight="similarity",
        seed=SEED,
        k=0.34,
        iterations=800,
    )
    coordinates = np.asarray(list(positions.values()), dtype=float)
    xmin, ymin = coordinates.min(axis=0)
    xrange, yrange = np.ptp(coordinates, axis=0) + 1e-8
    for node, (xpos, ypos) in positions.items():
        positions[node] = np.asarray(
            [
                -0.92 + 1.84 * (xpos - xmin) / xrange,
                -0.92 + 1.32 * (ypos - ymin) / yrange,
            ]
        )

    candidate_nodes = [
        node for node in memory_nodes if graph.nodes[node]["role"] == "candidate"
    ]
    selected_nodes = [
        node for node in memory_nodes if graph.nodes[node]["role"] == "selected"
    ]
    qualities = np.asarray(
        [graph.nodes[node]["quality"] for node in memory_nodes], dtype=float
    )
    vmin, vmax = float(qualities.min()), float(qualities.max())
    memory_edges = [
        (left, right)
        for left, right, data in graph.edges(data=True)
        if data["edge_type"] == "memory"
    ]
    query_edges = [
        (left, right)
        for left, right, data in graph.edges(data=True)
        if data["edge_type"] == "query"
    ]
    neighbor_nodes = [
        node for node in memory_nodes if graph.nodes[node]["role"] == "neighbor"
    ]

    with mpl.rc_context(_ieee_style()):
        fig, ax = plt.subplots(figsize=(3.5, 3.35))
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=memory_edges,
            ax=ax,
            edge_color="#79b8d8",
            width=0.55,
            alpha=0.34,
        )
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=query_edges,
            ax=ax,
            edge_color="#d67b32",
            width=0.9,
            alpha=0.75,
            style="dashed",
        )

        common = {
            "G": graph,
            "pos": positions,
            "ax": ax,
            "node_size": 48,
            "cmap": "viridis",
            "vmin": vmin,
            "vmax": vmax,
        }
        nx.draw_networkx_nodes(
            nodelist=neighbor_nodes,
            node_color=[graph.nodes[node]["quality"] for node in neighbor_nodes],
            node_shape="o",
            edgecolors="white",
            linewidths=0.35,
            **common,
        )
        nx.draw_networkx_nodes(
            nodelist=candidate_nodes,
            node_color=[graph.nodes[node]["quality"] for node in candidate_nodes],
            node_shape="s",
            edgecolors="#d67b32",
            linewidths=1.15,
            **common,
        )
        selected_artist = nx.draw_networkx_nodes(
            nodelist=selected_nodes,
            node_color=[graph.nodes[node]["quality"] for node in selected_nodes],
            node_shape="D",
            edgecolors="#111111",
            linewidths=1.25,
            **common,
        )
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=["q"],
            ax=ax,
            node_shape="*",
            node_size=175,
            node_color="#c23b22",
            edgecolors="white",
            linewidths=0.8,
        )

        qx, qy = positions["q"]
        ax.annotate(
            r"$x_k$",
            (qx, qy),
            xytext=(6, 3),
            textcoords="offset points",
            fontsize=7,
            color="#8e2615",
            fontweight="bold",
        )

        colorbar = fig.colorbar(
            selected_artist,
            ax=ax,
            orientation="horizontal",
            fraction=0.055,
            pad=0.025,
            aspect=28,
        )
        colorbar.set_label(r"Experience quality $z_t$", labelpad=1)
        colorbar.ax.tick_params(labelsize=6, length=2, pad=1)

        legend = [
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor="#c23b22",
                markeredgecolor="white",
                markersize=9,
                label=r"Query $x_k$",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor="#7b8b8c",
                markeredgecolor="#d67b32",
                markersize=6,
                label=r"$2K$ candidates",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor="#7b8b8c",
                markeredgecolor="#111111",
                markersize=6,
                label=r"Final $K$",
            ),
            Line2D(
                [0],
                [0],
                color="#79b8d8",
                lw=1.1,
                label=rf"Cosine similarity $\geq {EDGE_THRESHOLD}$",
            ),
        ]
        ax.legend(
            handles=legend,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=2,
            frameon=False,
            columnspacing=0.9,
            handletextpad=0.4,
        )
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_axis_off()
        fig.tight_layout(pad=0.08)
        fig.savefig(STEM.with_suffix(".pdf"))
        fig.savefig(STEM.with_suffix(".png"), dpi=300)
        plt.close(fig)


def main() -> None:
    STEM.parent.mkdir(parents=True, exist_ok=True)
    graph, nodes, edges, metadata = build_graph()
    nodes.to_csv(STEM.with_name(STEM.name + "_nodes.csv"), index=False)
    edges.to_csv(STEM.with_name(STEM.name + "_edges.csv"), index=False)
    pd.DataFrame([metadata]).to_csv(
        STEM.with_name(STEM.name + "_summary.csv"), index=False
    )
    plot(graph)
    print(pd.DataFrame([metadata]).round(4).to_string(index=False))
    print(f"Wrote {STEM}.{{png,pdf}} and graph CSV outputs")


if __name__ == "__main__":
    main()
