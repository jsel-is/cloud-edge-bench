#!/usr/bin/env python3
"""Offline sensitivity of MEMOIR quality-aware retrieval to top-K.

The final memory from the 500-episode MEMOIR run is frozen. Queries are
stratified samples from the no-memory arm of the same experiment suite, so
they are representative but were not inserted into the evaluated memory.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from papers.memoir.eval_runner import SimState, observation_from_state
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.state import build_memory_embedding

ROOT = Path("storage/logs/agents/memoir/ablation_500ep_h3_new_ce_20261014")
MEMORY_PATH = ROOT / "memoir" / "memory.json"
QUERY_PATH = ROOT / "no_memory" / "step_metrics.csv"
OUT_DIR = Path("docs/figures")
STEM = OUT_DIR / "memoir_retrieval_k_sensitivity_ieee"
K_VALUES = (1, 3, 5, 10)
QUERIES_PER_SCENARIO = 100
SEED = 42

BLUE = "#1f4e79"
ORANGE = "#b85c38"
GREEN = "#2a9d8f"
GRAY = "#666666"


def ieee_style() -> dict[str, object]:
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }


def query_embedding(row: pd.Series, dim: int) -> np.ndarray:
    state = SimState(
        replicas=int(row["replicas"]),
        demand=float(row["demand"]),
        cpu_pct=float(row["cpu_pct"]),
        mem_pct=float(row["mem_pct"]),
        p95_ms=float(row["p95_ms"]),
        success_pct=float(row["success_pct"]),
    )
    observation = observation_from_state(
        state,
        str(row["scenario"]),
        int(row["episode"]),
    )
    vector = build_memory_embedding(observation, "frontend", dim=dim)
    return vector / (float(np.linalg.norm(vector)) + 1e-8)


def mean_pairwise_cosine_distance(vectors: np.ndarray) -> float:
    if len(vectors) < 2:
        return 0.0
    similarities = vectors @ vectors.T
    upper = similarities[np.triu_indices(len(vectors), k=1)]
    return float(np.mean(1.0 - upper))


def confidence95(values: pd.Series) -> float:
    if len(values) < 2:
        return 0.0
    return float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def evaluate() -> tuple[pd.DataFrame, pd.DataFrame]:
    memory = OrchestrationMemory()
    memory.load(MEMORY_PATH)
    vectors = np.asarray([item.state for item in memory.items], dtype=np.float32)
    qualities = np.asarray([item.quality for item in memory.items], dtype=float)
    actions = np.asarray([item.action for item in memory.items], dtype=int)

    steps = pd.read_csv(QUERY_PATH)
    rng = np.random.default_rng(SEED)
    sampled = []
    for scenario, group in steps.groupby("scenario", sort=True):
        count = min(QUERIES_PER_SCENARIO, len(group))
        indices = rng.choice(group.index.to_numpy(), size=count, replace=False)
        part = steps.loc[indices].copy()
        part["query_scenario"] = scenario
        sampled.append(part)
    queries = pd.concat(sampled, ignore_index=True)

    rows: list[dict[str, object]] = []
    selected_indices: dict[int, set[int]] = {k: set() for k in K_VALUES}
    for query_id, row in queries.iterrows():
        query = query_embedding(row, memory.dim)
        for k in K_VALUES:
            started = time.perf_counter()
            similarities = vectors @ query
            candidate_count = min(2 * k, len(memory))
            candidate_indices = np.argpartition(
                -similarities, candidate_count - 1
            )[:candidate_count]
            candidate_indices = candidate_indices[
                np.argsort(-similarities[candidate_indices])
            ]

            # Actual MEMOIR rule: top-2K by similarity, then top-K by quality.
            rerank_order = np.argsort(
                -qualities[candidate_indices], kind="stable"
            )
            selected = candidate_indices[rerank_order[:k]]
            sim_only = candidate_indices[:k]
            elapsed_ms = (time.perf_counter() - started) * 1_000.0
            selected_indices[k].update(int(index) for index in selected)

            selected_vectors = vectors[selected]
            rows.append(
                {
                    "query_id": query_id,
                    "scenario": row["scenario"],
                    "episode": int(row["episode"]),
                    "step": int(row["step"]),
                    "k": k,
                    "mean_similarity": float(np.mean(similarities[selected])),
                    "min_similarity": float(np.min(similarities[selected])),
                    "mean_quality_z": float(np.mean(qualities[selected])),
                    "min_quality_z": float(np.min(qualities[selected])),
                    "similarity_only_quality_z": float(
                        np.mean(qualities[sim_only])
                    ),
                    "quality_rerank_gain": float(
                        np.mean(qualities[selected])
                        - np.mean(qualities[sim_only])
                    ),
                    "pairwise_cosine_distance": (
                        mean_pairwise_cosine_distance(selected_vectors)
                    ),
                    "unique_actions": int(len(np.unique(actions[selected]))),
                    "retrieval_ms": elapsed_ms,
                }
            )

    raw = pd.DataFrame(rows)
    summary_rows = []
    for k, group in raw.groupby("k", sort=True):
        summary_rows.append(
            {
                "k": int(k),
                "n_queries": len(group),
                "mean_similarity": group["mean_similarity"].mean(),
                "mean_similarity_ci95": confidence95(group["mean_similarity"]),
                "mean_min_similarity": group["min_similarity"].mean(),
                "mean_quality_z": group["mean_quality_z"].mean(),
                "mean_quality_z_ci95": confidence95(group["mean_quality_z"]),
                "mean_min_quality_z": group["min_quality_z"].mean(),
                "similarity_only_quality_z": (
                    group["similarity_only_quality_z"].mean()
                ),
                "quality_rerank_gain": group["quality_rerank_gain"].mean(),
                "pairwise_cosine_distance": (
                    group["pairwise_cosine_distance"].mean()
                ),
                "mean_unique_actions": group["unique_actions"].mean(),
                "memory_coverage_fraction": (
                    len(selected_indices[int(k)]) / len(memory)
                ),
                "retrieval_ms_mean": group["retrieval_ms"].mean(),
                "retrieval_ms_p95": group["retrieval_ms"].quantile(0.95),
            }
        )
    return raw, pd.DataFrame(summary_rows)


def plot(summary: pd.DataFrame) -> None:
    x = summary["k"].to_numpy()
    with mpl.rc_context(ieee_style()):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.15))

        ax = axes[0]
        ax.errorbar(
            x,
            summary["mean_similarity"],
            yerr=summary["mean_similarity_ci95"],
            color=BLUE,
            marker="o",
            capsize=2,
        )
        ax.plot(
            x,
            summary["mean_min_similarity"],
            color=BLUE,
            marker="s",
            linestyle="--",
            label="Minimum",
        )
        ax.set_ylabel("Cosine similarity")
        ax.set_title("(a) State relevance")
        ax.legend(frameon=False, loc="lower left")

        ax = axes[1]
        ax.errorbar(
            x,
            summary["mean_quality_z"],
            yerr=summary["mean_quality_z_ci95"],
            color=GREEN,
            marker="o",
            capsize=2,
            label="Quality-aware",
        )
        ax.plot(
            x,
            summary["similarity_only_quality_z"],
            color=ORANGE,
            marker="^",
            linestyle="--",
            label="Similarity-only",
        )
        ax.set_ylabel("Retrieved quality $z$")
        ax.set_title("(b) Outcome quality")
        ax.legend(frameon=False, loc="lower left")

        ax = axes[2]
        ax.plot(
            x,
            summary["pairwise_cosine_distance"],
            color=GRAY,
            marker="o",
            label="Set diversity",
        )
        ax.set_ylabel("Mean cosine distance")
        ax.set_title("(c) Context diversity")

        for ax in axes:
            ax.set_xlabel("Retrieved experiences, $K$")
            ax.set_xticks(x)
            ax.grid(True, alpha=0.3, linewidth=0.4)
            ax.set_axisbelow(True)

        fig.tight_layout(pad=0.25, w_pad=0.8)
        fig.savefig(STEM.with_suffix(".pdf"))
        fig.savefig(STEM.with_suffix(".png"), dpi=300)
        plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw, summary = evaluate()
    raw.to_csv(STEM.with_name(STEM.name + "_queries.csv"), index=False)
    summary.to_csv(STEM.with_name(STEM.name + "_summary.csv"), index=False)
    plot(summary)
    print(summary.round(6).to_string(index=False))
    print(f"Wrote {STEM}.{{png,pdf}} and CSV outputs")


if __name__ == "__main__":
    main()
