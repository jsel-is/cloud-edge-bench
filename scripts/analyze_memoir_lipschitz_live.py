#!/usr/bin/env python3
"""Aggregate the live MEMOIR Lipschitz on/off smoke suite."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any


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


def _values(rows: list[dict[str, str]], field: str) -> list[float]:
    return [number for row in rows if (number := _float(row.get(field))) is not None]


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _experiment_dir(condition_dir: Path) -> Path:
    root = condition_dir / "experiment"
    nested = root / "bursty_service_density_smoke"
    return nested if nested.exists() else root


def aggregate_condition(condition_dir: Path) -> dict[str, Any]:
    meta = json.loads((condition_dir / "meta.json").read_text(encoding="utf-8"))
    health = {}
    health_path = condition_dir / "agent_health.json"
    if health_path.exists():
        health = json.loads(health_path.read_text(encoding="utf-8"))
    experiment = _experiment_dir(condition_dir)
    latency_rows = _rows(experiment / "latency.csv")
    success_rows = _rows(experiment / "success_rate.csv")
    replica_rows = _rows(experiment / "replica_utilization.csv")
    action_rows = _rows(condition_dir / "action_history.csv")
    services = set(meta.get("managed_services") or [])
    totals: dict[str, float] = {}
    for row in replica_rows:
        if services and row.get("service") not in services:
            continue
        replicas = _float(row.get("running_replicas"))
        if replicas is None:
            replicas = _float(row.get("total_replicas"))
        if replicas is not None:
            timestamp = str(row.get("timestamp", ""))
            totals[timestamp] = totals.get(timestamp, 0.0) + replicas
    accepted = [row for row in action_rows if str(row.get("accepted", "")).lower() == "true"]
    changed = [
        row
        for row in accepted
        if _float(row.get("old_replicas")) != _float(row.get("new_replicas"))
    ]
    p95 = _values(latency_rows, "p95_ms")
    return {
        "condition": meta.get("condition", condition_dir.name),
        "lipschitz_world_model": health.get("lipschitz_world_model"),
        "imagination_decision_margin": health.get("imagination_decision_margin"),
        "sample_count": len(latency_rows),
        "mean_end_to_end_p95_latency_ms": _mean(p95),
        "mean_success_rate_pct": _mean(_values(success_rows, "success_pct")),
        "mean_total_managed_replicas": _mean(list(totals.values())),
        "controller_decision_count": len(action_rows),
        "replica_change_count": len(changed),
        "replica_change_rate_pct": (
            100 * len(changed) / len(action_rows) if action_rows else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    for name in ("unconstrained", "lipschitz"):
        condition = args.suite / name
        if (condition / "meta.json").exists():
            summaries.append(aggregate_condition(condition))
    if not summaries:
        raise ValueError(f"No live snapshots in {args.suite}")
    (args.suite / "live_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    with (args.suite / "live_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    by_name = {row["condition"]: row for row in summaries}
    if "unconstrained" in by_name and "lipschitz" in by_name:
        left, right = by_name["unconstrained"], by_name["lipschitz"]
        delta = {
            "mean_end_to_end_p95_latency_ms": (
                (right["mean_end_to_end_p95_latency_ms"] or 0)
                - (left["mean_end_to_end_p95_latency_ms"] or 0)
            ),
            "mean_success_rate_pct": (
                (right["mean_success_rate_pct"] or 0) - (left["mean_success_rate_pct"] or 0)
            ),
            "replica_change_count": (
                (right["replica_change_count"] or 0) - (left["replica_change_count"] or 0)
            ),
        }
        (args.suite / "live_delta.json").write_text(
            json.dumps(delta, indent=2) + "\n", encoding="utf-8"
        )
    print(args.suite / "live_summary.csv")


if __name__ == "__main__":
    main()
