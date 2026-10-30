#!/usr/bin/env python3
"""Plot the offline MEMOIR computational-scalability ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("storage/logs/agents/memoir")
DEFAULT_STEM = Path("docs/figures/memoir_scalability_ieee")

BLUE = "#1f4e79"
ORANGE = "#b85c38"
GREEN = "#2a9d8f"
PURPLE = "#6f4e7c"
GRID = "#d5d5d5"


def _style() -> dict[str, object]:
    return {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "DejaVu Serif",
            "STIXGeneral",
            "serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }


def _resolve_summary(path: Path | None) -> Path:
    if path is not None:
        candidate = (
            path / "scalability_summary.csv" if path.is_dir() else path
        )
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        return candidate
    candidates = sorted(
        DEFAULT_ROOT.glob("scalability_offline_*/scalability_summary.csv"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "No scalability results found; pass --input explicitly."
        )
    return candidates[0]


def _errorbar(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    color: str,
    marker: str,
    label: str,
) -> None:
    ordered = frame.sort_values("scale_value")
    mean = ordered["latency_ms_mean"].to_numpy(dtype=float)
    low = ordered["latency_ms_ci95_low"].to_numpy(dtype=float)
    high = ordered["latency_ms_ci95_high"].to_numpy(dtype=float)
    ax.errorbar(
        ordered["scale_value"],
        mean,
        yerr=np.vstack([mean - low, high - mean]),
        color=color,
        marker=marker,
        markersize=4,
        capsize=2,
        elinewidth=0.7,
        label=label,
    )


def plot(summary: pd.DataFrame, stem: Path) -> None:
    collector = summary[
        (summary["sweep"] == "cluster_nodes")
        & (summary["component"] == "telemetry_processing")
    ]
    graph = summary[
        (summary["sweep"] == "service_graph")
        & (summary["component"] == "graph_construction")
    ]
    decision = summary[summary["sweep"] == "eligible_targets"]

    if collector.empty or graph.empty or decision.empty:
        raise ValueError("Summary CSV is missing one or more required sweeps")

    with mpl.rc_context(_style()):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75))

        _errorbar(
            axes[0],
            collector,
            color=BLUE,
            marker="o",
            label="Collector processing",
        )
        axes[0].set_title("(a) Cluster telemetry")
        axes[0].set_xlabel("Infrastructure nodes")
        axes[0].set_ylabel("Latency (ms)")
        axes[0].set_xticks(collector["scale_value"].astype(int))

        degree_colors = [BLUE, ORANGE, GREEN, PURPLE]
        degree_markers = ["o", "s", "D", "^"]
        for index, (degree, frame) in enumerate(
            graph.groupby("mean_degree", sort=True)
        ):
            _errorbar(
                axes[1],
                frame,
                color=degree_colors[index % len(degree_colors)],
                marker=degree_markers[index % len(degree_markers)],
                label=rf"$\bar d={int(degree)}$",
            )
        axes[1].set_title("(b) Service-graph construction")
        axes[1].set_xlabel("Microservices")
        axes[1].set_ylabel("Latency (ms)")
        axes[1].set_xticks(sorted(graph["scale_value"].astype(int).unique()))
        axes[1].legend(
            loc="upper left",
            frameon=True,
            handlelength=1.5,
            borderpad=0.25,
        )

        components = [
            ("target_selection", ORANGE, "s", "Target selection"),
            ("memory_retrieval", GREEN, "D", "Memory retrieval"),
            ("latent_imagination", PURPLE, "^", "Latent imagination"),
            (
                "short_horizon_pipeline",
                BLUE,
                "o",
                "Complete short horizon",
            ),
        ]
        for component, color, marker, label in components:
            frame = decision[decision["component"] == component]
            _errorbar(
                axes[2],
                frame,
                color=color,
                marker=marker,
                label=label,
            )
        axes[2].set_title(
            r"(c) Bounded action pipeline ($|\mathcal{A}|=3$)"
        )
        axes[2].set_xlabel("Eligible target services")
        axes[2].set_ylabel("Latency (ms, log scale)")
        axes[2].set_yscale("log")
        axes[2].set_xticks([1, 25, 50, 100])
        axes[2].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.28),
            ncol=2,
            frameon=True,
            handlelength=1.4,
            borderpad=0.25,
            columnspacing=0.8,
        )

        for ax in axes:
            ax.grid(
                True,
                linestyle="--",
                color=GRID,
                linewidth=0.45,
                alpha=0.8,
            )
            ax.set_axisbelow(True)

        fig.tight_layout(rect=(0, 0.13, 1, 1), pad=0.2, w_pad=0.8)
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)


def _endpoint_change(frame: pd.DataFrame) -> tuple[float, float, float]:
    ordered = frame.sort_values("scale_value")
    first = float(ordered.iloc[0]["latency_ms_mean"])
    last = float(ordered.iloc[-1]["latency_ms_mean"])
    growth = 100.0 * (last - first) / max(first, 1e-12)
    return first, last, growth


def paper_text(summary: pd.DataFrame, source: Path) -> str:
    collector = summary[
        (summary["sweep"] == "cluster_nodes")
        & (summary["component"] == "telemetry_processing")
    ]
    graph = summary[
        (summary["sweep"] == "service_graph")
        & (summary["component"] == "graph_construction")
    ]
    decision = summary[
        (summary["sweep"] == "eligible_targets")
        & (summary["component"] == "short_horizon_pipeline")
    ]
    target = summary[
        (summary["sweep"] == "eligible_targets")
        & (summary["component"] == "target_selection")
    ]
    c0, c1, cg = _endpoint_change(collector)
    d0, d1, dg = _endpoint_change(decision)
    t0, t1, tg = _endpoint_change(target)

    maximum_services = int(graph["scale_value"].max())
    densest = graph[graph["scale_value"] == maximum_services].sort_values(
        "mean_degree"
    ).iloc[-1]

    paragraph = (
        "In the offline computational-scalability study, synthetic telemetry "
        f"processing increased from {c0:.3f} to {c1:.3f} ms "
        f"({cg:+.1f}%) as the modeled cluster grew from "
        f"{int(collector['scale_value'].min())} to "
        f"{int(collector['scale_value'].max())} nodes. Graph construction "
        f"for {maximum_services} services and mean degree "
        f"{int(densest['mean_degree'])} required "
        f"{float(densest['latency_ms_mean']):.3f} ms. Increasing the eligible "
        f"service pool from {int(target['scale_value'].min())} to "
        f"{int(target['scale_value'].max())} raised target-selection cost "
        f"from {t0:.4f} to {t1:.4f} ms ({tg:+.1f}%), while the complete "
        f"short-horizon pipeline changed from {d0:.3f} to {d1:.3f} ms "
        f"({dg:+.1f}%). The planner retained a fixed three-action candidate "
        "set after service selection, preventing combinatorial growth with "
        "the service graph."
    )
    caption = (
        "Offline computational scalability of MEMOIR. Error bars denote "
        "95% bootstrap confidence intervals. Telemetry measurements include "
        "local result processing but exclude network RTT; the study does not "
        "measure Kubernetes actuation latency or closed-loop QoS on larger "
        "physical deployments."
    )
    return (
        f"Source: {source}\n\nPaper paragraph:\n{paragraph}\n\n"
        f"Figure caption:\n{caption}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot MEMOIR offline scalability results"
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_STEM)
    args = parser.parse_args()

    source = _resolve_summary(args.input)
    summary = pd.read_csv(source)
    plot(summary, args.out)
    text = paper_text(summary, source)
    text_path = args.out.with_name(args.out.name + "_paper_text.txt")
    text_path.write_text(text)
    print(text)
    print(f"Wrote {args.out}.{{png,pdf}} and {text_path}")


if __name__ == "__main__":
    main()
