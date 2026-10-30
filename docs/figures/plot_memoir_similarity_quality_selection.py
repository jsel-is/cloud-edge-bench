#!/usr/bin/env python3
"""IEEE-ready similarity-versus-quality view of MEMOIR retrieval."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from papers.memoir.eval_runner import SimState, observation_from_state
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.state import build_memory_embedding

ROOT = Path("storage/logs/agents/memoir/ablation_500ep_h3_new_ce_20261014")
MEMORY_PATH = ROOT / "memoir" / "memory.json"
QUERY_PATH = ROOT / "no_memory" / "step_metrics.csv"
STEM = Path("docs/figures/memoir_similarity_quality_selection_ieee")

K = 5
QUERY_ROW_INDEX = 18698

MEMORY_COLOR = "brown"
CANDIDATE_COLOR = "orange"
SELECTED_COLOR = "green"
GRID_COLOR = "#d5d5d5"


def _ieee_style() -> dict[str, object]:
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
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


def retrieval_data() -> tuple[pd.DataFrame, dict[str, object]]:
    memory = OrchestrationMemory()
    memory.load(MEMORY_PATH)
    vectors = np.asarray([item.state for item in memory.items], dtype=np.float32)
    qualities = np.asarray([item.quality for item in memory.items], dtype=float)

    query_row = pd.read_csv(QUERY_PATH).loc[QUERY_ROW_INDEX]
    query = _query_embedding(query_row, memory.dim)
    similarities = vectors @ query

    candidates = np.argsort(-similarities)[: 2 * K]
    selected = candidates[
        np.argsort(-qualities[candidates], kind="stable")[:K]
    ]
    candidate_set = set(int(index) for index in candidates)
    selected_set = set(int(index) for index in selected)

    rows = []
    candidate_rank = {
        int(memory_index): rank
        for rank, memory_index in enumerate(candidates, start=1)
    }
    for memory_index, item in enumerate(memory.items):
        role = (
            "selected"
            if memory_index in selected_set
            else "candidate"
            if memory_index in candidate_set
            else "memory"
        )
        rows.append(
            {
                "memory_index": memory_index,
                "cosine_similarity": float(similarities[memory_index]),
                "quality_z": float(item.quality),
                "action": int(item.action),
                "role": role,
                "candidate_rank": candidate_rank.get(memory_index),
            }
        )

    top_similarity_k = set(int(index) for index in candidates[:K])
    metadata: dict[str, object] = {
        "query_row_index": QUERY_ROW_INDEX,
        "scenario": str(query_row["scenario"]),
        "episode": int(query_row["episode"]),
        "memory_size": len(memory.items),
        "k": K,
        "candidate_pool_size": 2 * K,
        "candidate_similarity_cutoff": float(similarities[candidates[-1]]),
        "selected_quality_cutoff": float(np.min(qualities[selected])),
        "candidate_mean_similarity": float(np.mean(similarities[candidates])),
        "selected_mean_similarity": float(np.mean(similarities[selected])),
        "candidate_mean_quality": float(np.mean(qualities[candidates])),
        "selected_mean_quality": float(np.mean(qualities[selected])),
        "similarity_top_k_overlap": len(top_similarity_k & selected_set),
    }
    return pd.DataFrame(rows), metadata


def _scatter_stages(ax: plt.Axes, data: pd.DataFrame) -> None:
    candidates = data[data["role"].isin(["candidate", "selected"])]
    selected = data[data["role"] == "selected"]
    ax.scatter(
        data["cosine_similarity"],
        data["quality_z"],
        s=24,
        color=MEMORY_COLOR,
        alpha=0.18,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    ax.scatter(
        candidates["cosine_similarity"],
        candidates["quality_z"],
        s=105,
        marker="s",
        facecolor=CANDIDATE_COLOR,
        edgecolor="white",
        linewidth=0.9,
        zorder=3,
    )
    ax.scatter(
        selected["cosine_similarity"],
        selected["quality_z"],
        s=125,
        marker="D",
        facecolor=SELECTED_COLOR,
        edgecolor="#173d2c",
        linewidth=1.0,
        zorder=4,
    )


def plot(data: pd.DataFrame, metadata: dict[str, object]) -> None:
    candidates = data[data["role"].isin(["candidate", "selected"])].sort_values(
        "candidate_rank"
    )
    selected = data[data["role"] == "selected"]
    similarity_cutoff = float(metadata["candidate_similarity_cutoff"])
    quality_cutoff = float(metadata["selected_quality_cutoff"])

    with mpl.rc_context(_ieee_style()):
        fig, ax = plt.subplots(figsize=(10, 7))
        _scatter_stages(ax, data)

        zoom_margin = max(
            0.00006,
            0.6
            * (
                float(candidates["cosine_similarity"].max())
                - float(candidates["cosine_similarity"].min())
            ),
        )
        ax.set_xlabel(r"Cosine similarity to query $x_k$")
        ax.set_ylabel(r"Experience quality $z_\tau$")
        ax.set_xlim(
            float(candidates["cosine_similarity"].min()) - zoom_margin,
            min(
                1.0,
                float(candidates["cosine_similarity"].max()) + 0.25 * zoom_margin,
            ),
        )
        visible = data[
            (data["cosine_similarity"] >= ax.get_xlim()[0])
            & (data["cosine_similarity"] <= ax.get_xlim()[1])
        ]
        ax.set_ylim(
            float(visible["quality_z"].min()) - 0.012,
            float(visible["quality_z"].max()) + 0.012,
        )
        ax.axvline(
            similarity_cutoff,
            color=CANDIDATE_COLOR,
            linestyle=(0, (3, 2)),
            linewidth=0.9,
            alpha=0.9,
            zorder=2,
        )
        ax.axhline(
            quality_cutoff,
            color=SELECTED_COLOR,
            linestyle=(0, (1.5, 1.5)),
            linewidth=0.9,
            alpha=0.9,
            zorder=2,
        )
        ax.text(
            similarity_cutoff,
            ax.get_ylim()[0] + 0.006,
            r"$2K$ cutoff",
            color=CANDIDATE_COLOR,
            fontsize=11,
            ha="right",
            va="bottom",
            rotation=90,
        )
        ax.text(
            ax.get_xlim()[0] + 0.00001,
            quality_cutoff + 0.004,
            r"final-$K$ quality cutoff",
            color=SELECTED_COLOR,
            fontsize=11,
            ha="left",
            va="bottom",
        )

        for _, row in candidates.iterrows():
            is_selected = row["role"] == "selected"
            ax.annotate(
                f"E{int(row['candidate_rank'])}",
                (float(row["cosine_similarity"]), float(row["quality_z"])),
                xytext=(5, 5 if is_selected else -11),
                textcoords="offset points",
                fontsize=11,
                color="#173d2c" if is_selected else "#8a4715",
                fontweight="bold" if is_selected else "normal",
            )

        ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)

        legend = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=MEMORY_COLOR,
                markeredgecolor="none",
                alpha=0.55,
                markersize=8,
                label="Stored experiences",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor=CANDIDATE_COLOR,
                markeredgecolor="white",
                markersize=9,
                label=r"Top-$2K$ candidates",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor=SELECTED_COLOR,
                markeredgecolor="#173d2c",
                markersize=9,
                label=r"Final $K$ experiences",
            ),
        ]
        ax.legend(
            handles=legend,
            loc="upper left",
            frameon=True,
            handlelength=2.0,
        )
        fig.tight_layout()
        fig.savefig(STEM.with_suffix(".pdf"))
        fig.savefig(STEM.with_suffix(".png"), dpi=300)
        plt.close(fig)


def main() -> None:
    STEM.parent.mkdir(parents=True, exist_ok=True)
    data, metadata = retrieval_data()
    data.to_csv(STEM.with_name(STEM.name + "_data.csv"), index=False)
    pd.DataFrame([metadata]).to_csv(
        STEM.with_name(STEM.name + "_summary.csv"), index=False
    )
    plot(data, metadata)
    print(pd.DataFrame([metadata]).round(5).to_string(index=False))
    print(f"Wrote {STEM}.{{png,pdf}} and CSV outputs")


if __name__ == "__main__":
    main()
