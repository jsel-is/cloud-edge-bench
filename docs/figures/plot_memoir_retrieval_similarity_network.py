#!/usr/bin/env python3
"""IEEE-ready co-retrieval network for the frozen MEMOIR memory.

Nodes are the 50 experiences most frequently returned for held-out states.
Edges join each node to its most similar peers in the selected set. This
visualizes operational-state coherence; it does not represent textual
semantic similarity or prove that a retrieved action caused its outcome.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from papers.memoir.eval_runner import SimState, observation_from_state
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.state import build_memory_embedding

ROOT = Path("storage/logs/agents/memoir/ablation_500ep_h3_new_ce_20261014")
MEMORY_PATH = ROOT / "memoir" / "memory.json"
QUERY_PATH = ROOT / "no_memory" / "step_metrics.csv"
STEM = Path("docs/figures/memoir_retrieval_similarity_network_ieee")
N_NODES = 50
TOP_K = 5
NEIGHBORS_PER_NODE = 7
QUERIES_PER_SCENARIO = 100
SEED = 42


def _ieee_style() -> dict[str, object]:
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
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


def build_graph() -> tuple[nx.Graph, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    memory = OrchestrationMemory()
    memory.load(MEMORY_PATH)
    vectors = np.asarray([item.state for item in memory.items], dtype=np.float32)
    qualities = np.asarray([item.quality for item in memory.items], dtype=float)

    steps = pd.read_csv(QUERY_PATH)
    rng = np.random.default_rng(SEED)
    sampled = []
    for _, group in steps.groupby("scenario", sort=True):
        count = min(QUERIES_PER_SCENARIO, len(group))
        sampled.append(
            group.loc[
                rng.choice(group.index.to_numpy(), size=count, replace=False)
            ]
        )

    retrieval_counts: Counter[int] = Counter()
    scenario_counts: dict[int, Counter[str]] = {}
    for _, row in pd.concat(sampled, ignore_index=True).iterrows():
        similarities = vectors @ _query_embedding(row, memory.dim)
        candidates = np.argpartition(-similarities, 2 * TOP_K - 1)[: 2 * TOP_K]
        candidates = candidates[np.argsort(-similarities[candidates])]
        selected = candidates[
            np.argsort(-qualities[candidates], kind="stable")[:TOP_K]
        ]
        for index in selected:
            key = int(index)
            retrieval_counts[key] += 1
            scenario_counts.setdefault(key, Counter())[str(row["scenario"])] += 1

    selected_memory = [
        index for index, _ in retrieval_counts.most_common(N_NODES)
    ]
    selected_vectors = vectors[selected_memory]
    similarities = selected_vectors @ selected_vectors.T

    graph = nx.Graph()
    for node, memory_index in enumerate(selected_memory):
        item = memory.items[memory_index]
        dominant_scenario = scenario_counts[memory_index].most_common(1)[0][0]
        graph.add_node(
            node,
            memory_index=memory_index,
            quality=float(item.quality),
            action=int(item.action),
            retrieval_count=int(retrieval_counts[memory_index]),
            dominant_scenario=dominant_scenario,
        )

    for node in range(N_NODES):
        neighbors = np.argsort(-similarities[node])[1 : NEIGHBORS_PER_NODE + 1]
        for neighbor in neighbors:
            left, right = sorted((node, int(neighbor)))
            graph.add_edge(left, right, similarity=float(similarities[left, right]))

    # Join otherwise separate workload neighborhoods with the most similar
    # cross-neighborhood links. These bridges preserve the visible clusters
    # while making a stable, compact force-directed layout possible.
    complete = nx.Graph()
    for left in range(N_NODES):
        for right in range(left + 1, N_NODES):
            complete.add_edge(
                left, right, distance=float(1.0 - similarities[left, right])
            )
    for left, right in nx.minimum_spanning_tree(
        complete, weight="distance"
    ).edges():
        if not graph.has_edge(left, right):
            graph.add_edge(
                left,
                right,
                similarity=float(similarities[left, right]),
                bridge=True,
            )

    weighted_degree = {
        node: sum(data["similarity"] for _, _, data in graph.edges(node, data=True))
        for node in graph.nodes
    }
    nx.set_node_attributes(graph, weighted_degree, "weighted_degree")

    node_rows = [
        {"node": node, **data} for node, data in graph.nodes(data=True)
    ]
    edge_rows = [
        {"source": left, "target": right, **data}
        for left, right, data in graph.edges(data=True)
    ]
    qualities_selected = np.asarray(
        [graph.nodes[node]["quality"] for node in graph.nodes], dtype=float
    )
    degrees = np.asarray(
        [graph.nodes[node]["weighted_degree"] for node in graph.nodes], dtype=float
    )
    stats = pd.DataFrame(
        [
            {
                "queries": sum(len(part) for part in sampled),
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "density": nx.density(graph),
                "mean_edge_similarity": np.mean(
                    [data["similarity"] for _, _, data in graph.edges(data=True)]
                ),
                "mean_quality_z": qualities_selected.mean(),
                "min_quality_z": qualities_selected.min(),
                "quality_degree_correlation": np.corrcoef(
                    qualities_selected, degrees
                )[0, 1],
            }
        ]
    )
    return graph, pd.DataFrame(node_rows), pd.DataFrame(edge_rows), stats


def plot(graph: nx.Graph) -> None:
    positions = nx.spring_layout(
        graph, weight="similarity", seed=SEED, k=0.78, iterations=600
    )
    qualities = np.asarray(
        [graph.nodes[node]["quality"] for node in graph.nodes], dtype=float
    )
    counts = np.asarray(
        [graph.nodes[node]["retrieval_count"] for node in graph.nodes], dtype=float
    )
    edge_similarities = np.asarray(
        [data["similarity"] for _, _, data in graph.edges(data=True)], dtype=float
    )
    widths = 0.25 + 1.15 * (
        (edge_similarities - edge_similarities.min())
        / (np.ptp(edge_similarities) + 1e-8)
    )
    sizes = 24 + 48 * (counts - counts.min()) / (np.ptp(counts) + 1e-8)

    with mpl.rc_context(_ieee_style()):
        fig, ax = plt.subplots(figsize=(3.5, 3.15))
        nx.draw_networkx_edges(
            graph,
            positions,
            ax=ax,
            edge_color="#73bfe2",
            width=widths,
            alpha=0.28,
        )
        nodes = nx.draw_networkx_nodes(
            graph,
            positions,
            ax=ax,
            node_color=qualities,
            node_size=sizes,
            cmap="viridis",
            vmin=float(qualities.min()),
            vmax=float(qualities.max()),
            edgecolors="white",
            linewidths=0.45,
        )
        nx.draw_networkx_labels(
            graph,
            positions,
            ax=ax,
            labels={node: str(node) for node in graph.nodes},
            font_size=4.2,
            font_color="white",
        )
        colorbar = fig.colorbar(nodes, ax=ax, orientation="horizontal", pad=0.025)
        colorbar.set_label("Operational quality $z$", labelpad=1)
        colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
        ax.set_axis_off()
        ax.margins(0.08)
        fig.tight_layout(pad=0.05)
        fig.savefig(STEM.with_suffix(".pdf"))
        fig.savefig(STEM.with_suffix(".png"), dpi=300)
        plt.close(fig)


def main() -> None:
    STEM.parent.mkdir(parents=True, exist_ok=True)
    graph, nodes, edges, stats = build_graph()
    nodes.to_csv(STEM.with_name(STEM.name + "_nodes.csv"), index=False)
    edges.to_csv(STEM.with_name(STEM.name + "_edges.csv"), index=False)
    stats.to_csv(STEM.with_name(STEM.name + "_stats.csv"), index=False)
    plot(graph)
    print(stats.round(4).to_string(index=False))
    print(f"Wrote {STEM}.{{png,pdf}} and graph CSV outputs")


if __name__ == "__main__":
    main()
