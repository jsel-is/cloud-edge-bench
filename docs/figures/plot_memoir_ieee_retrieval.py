#!/usr/bin/env python3
"""IEEE-ready MEMOIR retrieval figures (single- and double-column).

Outputs:
  docs/figures/memoir_efficiency_memory_ieee.{png,pdf}
  docs/figures/memoir_retrieval_neighborhoods_ieee.{png,pdf}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from papers.memoir.config import MemoirConfig
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.state import build_memory_embedding

OUT_DIR = Path(__file__).resolve().parent
ROOT = Path("storage/logs/agents/memoir/ablation_1000ep_experiments_20261013")

# IEEE-ish print style
INK = "#1a1a1a"
MEMOIR = "#1f4e79"
NOMEM = "#b85c38"
QUERY = "#c45c26"
FAR = "#8B4513"
GRID = "#d0d0d0"


def _ieee_rc() -> dict:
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
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }


def _rolling(y: np.ndarray, w: int = 25) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(y)
    m = s.rolling(w, min_periods=1).mean().to_numpy()
    sd = s.rolling(w, min_periods=1).std(ddof=0).fillna(0).to_numpy()
    return m, sd


def plot_efficiency_ieee() -> Path:
    """Single-column (~3.5 in) efficiency: MEMOIR vs no-memory."""
    memoir = pd.read_csv(ROOT / "memoir" / "episode_metrics.csv")
    no_mem = pd.read_csv(ROOT / "no_memory" / "episode_metrics.csv")
    x = np.arange(len(memoir))

    with mpl.rc_context(_ieee_rc()):
        fig, ax = plt.subplots(figsize=(3.5, 2.15))
        for df, color, label, ls in [
            (memoir, MEMOIR, "MEMOIR (w/ memory)", "-"),
            (no_mem, NOMEM, "No memory (LLM only)", "--"),
        ]:
            m, s = _rolling(df.mean_efficiency.to_numpy(), 25)
            ax.plot(x, m, color=color, lw=1.5, ls=ls, label=label)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.16, linewidth=0)

        ax.set_xlabel("Episode")
        ax.set_ylabel("Resource efficiency")
        ax.set_xlim(0, len(memoir) - 1)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, which="major", color=GRID, lw=0.4, alpha=0.9)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(INK)
        ax.tick_params(colors=INK)
        ax.legend(
            loc="lower right",
            frameon=True,
            fancybox=False,
            edgecolor="#cccccc",
            framealpha=0.95,
            borderpad=0.3,
            handlelength=2.2,
        )
        fig.tight_layout(pad=0.15)
        stem = OUT_DIR / "memoir_efficiency_memory_ieee"
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)
    return stem


def _emb_from_row(row: pd.Series, dim: int) -> np.ndarray:
    observation = {
        "metadata": {
            "services": [
                {
                    "name": "frontend",
                    "cpu_pct": float(row.cpu_pct),
                    "memory_pct": float(row.mem_pct),
                    "running_pods": int(row.replicas),
                    "latency_ms": float(row.p95_ms),
                }
            ],
            "nodes": [
                {
                    "cpu_pct": float(row.cpu_pct) * (0.7 + 0.05 * i),
                    "memory_pct": float(row.mem_pct) * (0.75 + 0.04 * i),
                }
                for i in range(6)
            ],
            "sla": {
                "p95_latency_ms": float(row.p95_ms),
                "success_rate_pct": float(row.success_pct),
            },
        }
    }
    v = build_memory_embedding(observation, "frontend", dim=dim)
    n = float(np.linalg.norm(v)) + 1e-8
    return (v / n).astype(np.float32)


def _pick_scenario_rows(steps: pd.DataFrame, scenarios: list[str]) -> list[pd.Series]:
    rows = []
    for sc in scenarios:
        sub = steps[steps.scenario == sc]
        # mid-run sample for a settled memory neighborhood
        rows.append(sub.iloc[len(sub) // 2])
    return rows


def plot_neighborhoods_ieee() -> Path:
    """Double-column (~7.16 in) retrieval neighborhood panels."""
    cfg = MemoirConfig(memory_dim=32, top_k=5, min_quality_retain=0.0)
    mem = OrchestrationMemory(cfg)
    mem.load(ROOT / "memoir" / "memory.json")
    mat = np.asarray([it.state for it in mem.items], dtype=np.float32)
    K = int(cfg.top_k)
    steps = pd.read_csv(ROOT / "memoir" / "step_metrics.csv")
    scenarios = ["normal", "network_degradation", "node_failure"]
    pretty = {
        "normal": "Normal",
        "network_degradation": "Network degradation",
        "node_failure": "Node failure",
    }
    query_rows = _pick_scenario_rows(steps, scenarios)

    panels = []
    for row in query_rows:
        q = _emb_from_row(row, cfg.memory_dim)
        sims = mat @ q
        pool_idx = np.argsort(-sims)[: 2 * K]
        pool = [(int(i), float(sims[i]), mem.items[int(i)]) for i in pool_idx]
        topk = sorted(pool, key=lambda t: t[2].quality, reverse=True)[:K]
        far_i = int(np.argmin(sims))
        far = (far_i, float(sims[far_i]), mem.items[far_i])
        panels.append((str(row.scenario), topk, far))

    with mpl.rc_context(_ieee_rc()):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35))
        for ax, (scenario, topk, far) in zip(axes, panels):
            # query
            ax.scatter(
                [0], [0], s=120, c=QUERY, zorder=5, edgecolors="white", linewidths=0.8
            )
            ax.text(0, -0.22, "query", ha="center", va="top", fontsize=7, color=QUERY)

            angs = np.linspace(0.2, 2 * np.pi - 0.2, len(topk), endpoint=True)
            for j, (_i, sim, it) in enumerate(topk):
                x, y = float(np.cos(angs[j])), float(np.sin(angs[j]))
                lw = 0.7 + 3.2 * max(0.0, min(1.0, (sim - 0.85) / 0.15))
                ax.plot([0, x], [0, y], color=MEMOIR, lw=lw, solid_capstyle="round", zorder=2)
                size = 45 + 160 * max(0.0, it.quality - 0.82)
                ax.scatter(
                    [x],
                    [y],
                    s=size,
                    c=MEMOIR,
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.6,
                )
                # compact labels outside ring
                ax.text(
                    1.38 * x,
                    1.38 * y,
                    f"$z$={it.quality:.2f}\nsim={sim:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color=INK,
                    linespacing=1.05,
                )

            # dissimilar control
            _fi, fsim, _fit = far
            fx, fy = 0.62, -0.92
            ax.plot([0, fx], [0, fy], color=FAR, lw=0.8, ls=(0, (2.5, 1.5)), zorder=1)
            ax.scatter(
                [fx], [fy], s=36, c=FAR, zorder=4, edgecolors="white", linewidths=0.5
            )
            ax.text(
                fx,
                fy - 0.28,
                f"far\nsim={fsim:.2f}",
                ha="center",
                va="top",
                fontsize=6,
                color=FAR,
                linespacing=1.05,
            )

            ax.set_xlim(-1.85, 1.85)
            ax.set_ylim(-1.85, 1.85)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(pretty.get(scenario, scenario), fontsize=8, pad=2, color=INK)

        # shared legend
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=QUERY,
                markersize=7,
                label="Query state",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=MEMOIR,
                markersize=7,
                label="Retrieved (top-$K$)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=FAR,
                markersize=5,
                label="Dissimilar control",
            ),
            Line2D([0], [0], color=MEMOIR, lw=2.0, label="Edge width $\\propto$ sim"),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=4,
            frameon=False,
            fontsize=7,
            bbox_to_anchor=(0.5, -0.02),
            handletextpad=0.35,
            columnspacing=1.2,
        )
        fig.tight_layout(rect=(0, 0.08, 1, 1), pad=0.2, w_pad=0.6)
        stem = OUT_DIR / "memoir_retrieval_neighborhoods_ieee"
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)
    return stem


def main() -> None:
    e = plot_efficiency_ieee()
    n = plot_neighborhoods_ieee()
    print(f"Wrote {e}.{{png,pdf}}")
    print(f"Wrote {n}.{{png,pdf}}")


if __name__ == "__main__":
    main()
