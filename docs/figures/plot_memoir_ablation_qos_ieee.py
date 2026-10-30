#!/usr/bin/env python3
"""IEEE-ready dual-axis QoS trajectory for the MEMOIR ablation."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path("storage/logs/agents/memoir/ablation_500ep_h3_new_ce_20261014")
OUT = Path(__file__).resolve().parent / "memoir_ablation_qos_ieee"
WINDOW = 25

VARIANTS = {
    "memoir": ("MEMOIR", "#1f4e79", "o"),
    "no_memory": ("No memory", "#b85c38", "s"),
    "rl_only": ("RL only", "#2a9d8f", "^"),
}

IEEE_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def rolling(values: pd.Series) -> np.ndarray:
    return values.rolling(WINDOW, min_periods=1).mean().to_numpy()


def main() -> None:
    exported: list[pd.DataFrame] = []

    with mpl.rc_context(IEEE_RC):
        # IEEE double-column width; remains legible after normal paper scaling.
        fig, ax_success = plt.subplots(figsize=(7.16, 2.75))
        ax_latency = ax_success.twinx()

        for key, (label, color, marker) in VARIANTS.items():
            frame = pd.read_csv(ROOT / key / "episode_metrics.csv")
            episode = frame["episode"].to_numpy()
            success = rolling(frame["mean_success_pct"])
            latency = rolling(frame["mean_p95_ms"])

            ax_success.plot(
                episode,
                success,
                color=color,
                linestyle="-",
                marker=marker,
                markevery=50,
                markersize=3.5,
                markerfacecolor="white",
                markeredgewidth=0.8,
                zorder=3,
            )
            ax_latency.plot(
                episode,
                latency,
                color=color,
                linestyle=(0, (4, 2)),
                linewidth=1.25,
                alpha=0.9,
                zorder=2,
            )
            exported.append(
                pd.DataFrame(
                    {
                        "episode": episode,
                        "variant": key,
                        "success_pct_rolling_25": success,
                        "p95_ms_rolling_25": latency,
                    }
                )
            )

        ax_success.set_xlabel("Episode")
        ax_success.set_ylabel("Request success rate (\\%)")
        ax_latency.set_ylabel(r"$p_{95}$ latency (ms)")
        ax_success.set_xlim(0, 499)
        ax_success.set_ylim(80, 101)
        ax_latency.set_ylim(50, 550)
        ax_success.set_xticks(np.arange(0, 501, 100))
        ax_success.set_yticks(np.arange(80, 101, 5))
        ax_latency.set_yticks(np.arange(50, 551, 100))

        ax_success.grid(True, color="#d0d0d0", linewidth=0.4, alpha=0.85)
        ax_success.set_axisbelow(True)
        ax_success.tick_params(direction="out", width=0.5, length=2.5)
        ax_latency.tick_params(direction="out", width=0.5, length=2.5)

        variant_handles = [
            Line2D(
                [0],
                [0],
                color=color,
                marker=marker,
                markerfacecolor="white",
                markersize=4,
                label=label,
            )
            for label, color, marker in VARIANTS.values()
        ]
        metric_handles = [
            Line2D([0], [0], color="#333333", linestyle="-", label="Success rate"),
            Line2D(
                [0],
                [0],
                color="#333333",
                linestyle=(0, (4, 2)),
                label=r"$p_{95}$ latency",
            ),
        ]
        first = ax_success.legend(
            handles=variant_handles,
            loc="upper left",
            ncol=3,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.2,
        )
        ax_success.add_artist(first)
        ax_success.legend(
            handles=metric_handles,
            loc="upper right",
            ncol=2,
            frameon=False,
            handlelength=2.3,
            columnspacing=1.2,
        )

        fig.tight_layout(pad=0.3)
        fig.savefig(OUT.with_suffix(".pdf"))
        fig.savefig(OUT.with_suffix(".png"), dpi=300)
        plt.close(fig)

    pd.concat(exported, ignore_index=True).to_csv(OUT.with_suffix(".csv"), index=False)
    print(f"Wrote {OUT}.{{pdf,png,csv}}")


if __name__ == "__main__":
    main()
