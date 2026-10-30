#!/usr/bin/env python3
"""IEEE figure and paper text for the five-service topology study."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("storage/logs")
DEFAULT_STEM = Path("docs/figures/topology_sensitivity_ieee")

DDQN_COLOR = "#1f4e79"
HPA_COLOR = "#8b1a1a"
PROCESSING_COLOR = "#2a9d8f"
GRID_COLOR = "#d5d5d5"
TOPOLOGY_ORDER = ["independent", "chain", "mesh"]
TOPOLOGY_LABELS = ["Independent", "Chain", "Mesh"]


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
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }


def _resolve_summary(path: Path | None) -> Path:
    if path is not None:
        candidate = path / "summary.csv" if path.is_dir() else path
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        return candidate
    candidates = sorted(
        DEFAULT_ROOT.glob("topology_sensitivity_*/summary.csv"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "No topology-sensitivity results found; pass --input."
        )
    return candidates[0]


def _ordered(
    summary: pd.DataFrame, controller: str
) -> pd.DataFrame:
    frame = summary[summary["controller"] == controller].copy()
    frame["topology"] = pd.Categorical(
        frame["topology"], categories=TOPOLOGY_ORDER, ordered=True
    )
    return frame.sort_values("topology")


def _bar_metric(
    ax: plt.Axes,
    summary: pd.DataFrame,
    metric: str,
    *,
    ylabel: str,
    title: str,
) -> None:
    x = np.arange(len(TOPOLOGY_ORDER), dtype=float)
    width = 0.34
    for offset, controller, color, label, hatch in [
        (-width / 2, "ddqn", DDQN_COLOR, "Frozen DDQN", ""),
        (width / 2, "hpa", HPA_COLOR, "HPA", "//"),
    ]:
        frame = _ordered(summary, controller)
        values = frame[metric].to_numpy(dtype=float)
        low = frame[f"{metric}_ci95_low"].to_numpy(dtype=float)
        high = frame[f"{metric}_ci95_high"].to_numpy(dtype=float)
        ax.bar(
            x + offset,
            values,
            width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            hatch=hatch,
            label=label,
            zorder=3,
        )
        ax.errorbar(
            x + offset,
            values,
            yerr=np.vstack([values - low, high - values]),
            fmt="none",
            color="#222222",
            capsize=2,
            elinewidth=0.7,
            zorder=4,
        )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, TOPOLOGY_LABELS)


def plot(summary: pd.DataFrame, stem: Path) -> None:
    required = {
        "topology",
        "controller",
        "mean_end_to_end_p95_ms",
        "mean_total_replicas",
        "mean_state_processing_ms",
        "mean_decision_latency_ms",
    }
    if not required.issubset(summary.columns):
        missing = sorted(required - set(summary.columns))
        raise ValueError(f"summary missing columns: {missing}")

    with mpl.rc_context(_style()):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55))
        _bar_metric(
            axes[0],
            summary,
            "mean_end_to_end_p95_ms",
            ylabel="End-to-end latency (ms)",
            title="(a) Topology-coupled latency",
        )
        _bar_metric(
            axes[1],
            summary,
            "mean_total_replicas",
            ylabel="Mean total replicas",
            title="(b) Resource footprint",
        )

        x = np.arange(len(TOPOLOGY_ORDER), dtype=float)
        width = 0.25
        ddqn = _ordered(summary, "ddqn")
        hpa = _ordered(summary, "hpa")
        processing = ddqn["mean_state_processing_ms"].to_numpy(dtype=float)
        axes[2].bar(
            x - width,
            processing,
            width,
            color=PROCESSING_COLOR,
            edgecolor="white",
            label="Graph/state processing",
            zorder=3,
        )
        axes[2].bar(
            x,
            ddqn["mean_decision_latency_ms"],
            width,
            color=DDQN_COLOR,
            edgecolor="white",
            label="DDQN decision",
            zorder=3,
        )
        axes[2].bar(
            x + width,
            hpa["mean_decision_latency_ms"],
            width,
            color=HPA_COLOR,
            edgecolor="white",
            hatch="//",
            label="HPA decision",
            zorder=3,
        )
        axes[2].set_title("(c) Offline processing overhead")
        axes[2].set_ylabel("Latency (ms, log scale)")
        axes[2].set_yscale("log")
        axes[2].set_xticks(x, TOPOLOGY_LABELS)
        axes[2].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.24),
            ncol=2,
            frameon=True,
            handlelength=1.2,
            columnspacing=0.8,
            borderpad=0.25,
        )

        axes[0].legend(
            loc="upper left",
            frameon=True,
            handlelength=1.4,
            borderpad=0.25,
        )
        for ax in axes:
            ax.grid(
                True,
                axis="y",
                linestyle="--",
                color=GRID_COLOR,
                linewidth=0.45,
                alpha=0.8,
            )
            ax.set_axisbelow(True)

        fig.tight_layout(rect=(0, 0.12, 1, 1), pad=0.2, w_pad=0.8)
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)


def paper_text(summary: pd.DataFrame, source: Path) -> str:
    lines = []
    for topology in TOPOLOGY_ORDER:
        ddqn = summary[
            (summary["topology"] == topology)
            & (summary["controller"] == "ddqn")
        ].iloc[0]
        hpa = summary[
            (summary["topology"] == topology)
            & (summary["controller"] == "hpa")
        ].iloc[0]
        lines.append(
            {
                "topology": topology,
                "ddqn_latency": float(ddqn["mean_end_to_end_p95_ms"]),
                "hpa_latency": float(hpa["mean_end_to_end_p95_ms"]),
                "ddqn_replicas": float(ddqn["mean_total_replicas"]),
                "hpa_replicas": float(hpa["mean_total_replicas"]),
                "processing": float(ddqn["mean_state_processing_ms"]),
            }
        )

    processing = [row["processing"] for row in lines]
    ddqn_replicas = [row["ddqn_replicas"] for row in lines]
    hpa_replicas = [row["hpa_replicas"] for row in lines]
    independent = lines[0]
    mesh = lines[-1]
    paragraph = (
        "To assess sensitivity to service-graph structure, we fixed the "
        "deployment at five services and varied only the directed call graph "
        "under paired bursty demand traces. Local graph/state processing "
        f"remained between {min(processing):.3f} and "
        f"{max(processing):.3f} ms across independent, chain, and mesh "
        "topologies. Moving from the independent graph to the mesh changed "
        f"mean end-to-end latency from {independent['ddqn_latency']:.1f} to "
        f"{mesh['ddqn_latency']:.1f} ms for frozen DDQN and from "
        f"{independent['hpa_latency']:.1f} to "
        f"{mesh['hpa_latency']:.1f} ms for HPA. Across the three graphs, "
        f"DDQN used {min(ddqn_replicas):.2f}--"
        f"{max(ddqn_replicas):.2f} mean total replicas, compared with "
        f"{min(hpa_replicas):.2f}--{max(hpa_replicas):.2f} for HPA."
    )
    caption = (
        "Offline sensitivity to five-service call-graph structure under "
        "paired bursty traces. Bars report means across seeds and error bars "
        "show 95% bootstrap confidence intervals. Processing measurements "
        "exclude network RTT, Prometheus scrape delay, and Kubernetes "
        "actuation."
    )
    return (
        f"Source: {source}\n\nPaper paragraph:\n{paragraph}\n\n"
        f"Figure caption:\n{caption}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot five-service topology sensitivity"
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
