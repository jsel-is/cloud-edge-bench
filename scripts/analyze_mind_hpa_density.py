#!/usr/bin/env python3
"""Aggregate the MIND/HPA managed-service density smoke suite."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _values(rows: Iterable[dict[str, str]], field: str) -> list[float]:
    return [number for row in rows if (number := _float(row.get(field))) is not None]


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _experiment_dir(condition_dir: Path) -> Path:
    root = condition_dir / "experiment"
    nested = root / "bursty_service_density_smoke"
    return nested if nested.exists() else root


def aggregate_condition(condition_dir: Path) -> dict[str, Any]:
    """Calculate one condition summary from snapshotted metrics."""
    meta = json.loads((condition_dir / "meta.json").read_text(encoding="utf-8"))
    experiment = _experiment_dir(condition_dir)
    latency_rows = _rows(experiment / "latency.csv")
    success_rows = _rows(experiment / "success_rate.csv")
    replica_rows = _rows(experiment / "replica_utilization.csv")
    action_rows = _rows(condition_dir / "action_history.csv")
    services = set(meta["managed_services"])

    totals_by_timestamp: dict[str, float] = {}
    for row in replica_rows:
        if row.get("service") not in services:
            continue
        replicas = _float(row.get("running_replicas"))
        if replicas is None:
            replicas = _float(row.get("total_replicas"))
        if replicas is not None:
            timestamp = str(row.get("timestamp", ""))
            totals_by_timestamp[timestamp] = totals_by_timestamp.get(timestamp, 0) + replicas

    p95_latency = _values(latency_rows, "p95_ms")
    success = _values(success_rows, "success_pct")
    replica_totals = list(totals_by_timestamp.values())
    decision_latency = _values(action_rows, "latency_ms")
    accepted = [row for row in action_rows if str(row.get("accepted", "")).lower() == "true"]
    changed = [
        row
        for row in accepted
        if _float(row.get("old_replicas")) != _float(row.get("new_replicas"))
    ]
    timestamps = _values(latency_rows, "timestamp")
    duration = max(timestamps) - min(timestamps) if len(timestamps) > 1 else 0.0

    controller_id = str(meta["controller"])
    return {
        "condition": meta["condition"],
        "controller": "MIND" if controller_id == "dueling_ddqn" else "HPA",
        "controller_id": controller_id,
        "managed_service_count": int(meta["managed_service_count"]),
        "managed_services": list(meta["managed_services"]),
        "sample_count": len(latency_rows),
        "observed_duration_seconds": round(duration, 3),
        "mean_end_to_end_p95_latency_ms": _mean(p95_latency),
        "p95_end_to_end_p95_latency_ms": _percentile(p95_latency, 95),
        "mean_success_rate_pct": _mean(success),
        "mean_total_managed_replicas": _mean(replica_totals),
        "p95_total_managed_replicas": _percentile(replica_totals, 95),
        "controller_decision_count": len(action_rows),
        "mean_controller_decision_latency_ms": _mean(decision_latency),
        "p95_controller_decision_latency_ms": _percentile(decision_latency, 95),
        "accepted_action_count": len(accepted),
        "replica_change_count": len(changed),
        "replica_change_rate_pct": 100 * len(changed) / len(action_rows) if action_rows else None,
    }


def aggregate_suite(suite_dir: Path) -> list[dict[str, Any]]:
    summaries = []
    for condition in sorted(suite_dir.iterdir()):
        if condition.is_dir() and (condition / "meta.json").exists():
            summaries.append(aggregate_condition(condition))
    return sorted(summaries, key=lambda row: (row["managed_service_count"], row["controller"]))


def _display(value: object, digits: int = 2) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_outputs(suite_dir: Path, summaries: list[dict[str, Any]]) -> None:
    if not summaries:
        raise ValueError(f"No condition snapshots found in {suite_dir}")
    json_path = suite_dir / "density_summary.json"
    json_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")

    csv_rows = [{**row, "managed_services": ";".join(row["managed_services"])} for row in summaries]
    with (suite_dir / "density_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    lines = [
        "| Controller | Managed N | Mean E2E P95 (ms) | Success (%) | Mean replicas | P95 controller (ms) | Replica changes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['controller']} | {row['managed_service_count']} | "
            f"{_display(row['mean_end_to_end_p95_latency_ms'])} | "
            f"{_display(row['mean_success_rate_pct'])} | "
            f"{_display(row['mean_total_managed_replicas'])} | "
            f"{_display(row['p95_controller_decision_latency_ms'])} | "
            f"{row['replica_change_count']} |"
        )
    lines += [
        "",
        "_HPA denotes this repository's utilization-formula baseline, not a native "
        "Kubernetes HPA custom resource. N is the number of managed services; all "
        "Online Boutique components remained physically deployed._",
    ]
    (suite_dir / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_figure(suite_dir, summaries)
    write_paper_text(suite_dir, summaries)


def write_figure(suite_dir: Path, summaries: list[dict[str, Any]]) -> None:
    ns = sorted({int(row["managed_service_count"]) for row in summaries})
    controllers = ["HPA", "MIND"]
    colors = {"HPA": "#4C78A8", "MIND": "#E45756"}
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)
    metrics = [
        ("mean_end_to_end_p95_latency_ms", "Mean end-to-end P95 latency (ms)"),
        ("mean_total_managed_replicas", "Mean managed replicas"),
    ]
    for axis, (metric, ylabel) in zip(axes, metrics):
        for index, controller in enumerate(controllers):
            positions = [i + (index - 0.5) * width for i in range(len(ns))]
            values = []
            for n in ns:
                row = next(
                    (
                        item
                        for item in summaries
                        if item["controller"] == controller
                        and int(item["managed_service_count"]) == n
                    ),
                    {},
                )
                values.append(row.get(metric) or 0)
            axis.bar(
                positions,
                values,
                width=width,
                label=controller,
                color=colors[controller],
                edgecolor="black",
                linewidth=0.4,
            )
        axis.set_xticks(range(len(ns)), [str(n) for n in ns])
        axis.set_xlabel("Managed services (N)")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.3, linewidth=0.5)
    axes[0].legend(frameon=False)
    fig.savefig(suite_dir / "mind_hpa_density_ieee.pdf", bbox_inches="tight")
    fig.savefig(suite_dir / "mind_hpa_density_ieee.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_paper_text(suite_dir: Path, summaries: list[dict[str, Any]]) -> None:
    by_key = {(row["controller"], row["managed_service_count"]): row for row in summaries}
    observations = []
    for n in sorted({row["managed_service_count"] for row in summaries}):
        hpa, mind = by_key.get(("HPA", n)), by_key.get(("MIND", n))
        if not hpa or not mind:
            continue
        observations.append(
            f"At N={n}, MIND recorded a mean end-to-end P95 latency of "
            f"{_display(mind['mean_end_to_end_p95_latency_ms'])} ms and "
            f"{_display(mind['mean_total_managed_replicas'])} mean managed replicas; "
            f"the HPA-formula baseline recorded "
            f"{_display(hpa['mean_end_to_end_p95_latency_ms'])} ms and "
            f"{_display(hpa['mean_total_managed_replicas'])}, respectively."
        )
    text = (
        "Managed-service-count sensitivity. We compared a frozen MIND Dueling DDQN "
        "checkpoint with the repository's utilization-formula HPA baseline at 15 s "
        "decision intervals and identical replica bounds. "
        + " ".join(observations)
        + " This smoke-scale experiment changes only the number of services under "
        "controller management: all Online Boutique components remain deployed, so "
        "the result must not be interpreted as physical service-density scalability. "
        "The HPA baseline is an in-process formula implementation, not a native "
        "Kubernetes HPA resource. Controller computation is reported separately by "
        "the CPU-only sequential decision-overhead sweep.\n"
    )
    (suite_dir / "paper_ready_results.txt").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    args = parser.parse_args()
    summaries = aggregate_suite(args.suite)
    write_outputs(args.suite, summaries)
    print(args.suite / "density_summary.csv")


if __name__ == "__main__":
    main()
