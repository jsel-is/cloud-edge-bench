"""Build offline RL transition datasets from controller action logs."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from external_agents.dqn.reward import reward_from_observation
from telemetry.schemas.config import get_settings

OFFLINE_STATE_DIM = 32
ACTION_TO_IDX = {
    "scale_down": 0,
    "maintain": 1,
    "scale_up": 2,
    "set_replicas": 1,
}
TERMINAL_STATUSES = {"completed", "stopped", "failed"}
SOURCE_FILES = ("action_history.csv", "dry_run_history.csv")


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    raw = row.get(key, "")
    if raw in ("", None):
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _bool(row: dict[str, str], key: str) -> bool:
    return str(row.get(key, "")).lower() in {"true", "1", "yes"}


def _parse_nodes(row: dict[str, str]) -> list[dict[str, Any]]:
    raw = row.get("node_utilization_json", "")
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _sla_latency_guess(row: dict[str, str]) -> float:
    status = str(row.get("sla_status", "healthy")).lower()
    if status == "critical":
        return 350.0
    if status == "warning":
        return 220.0
    return 120.0


def row_to_observation(row: dict[str, str]) -> dict[str, Any]:
    nodes = _parse_nodes(row)
    return {
        "metadata": {
            "sla": {
                "success_rate": _float(row, "success_rate", 100.0),
                "p95_latency_ms": _sla_latency_guess(row),
            },
            "nodes": [
                {
                    "cpu_capacity": 100.0,
                    "cpu_used": float(node.get("cpu_pct", node.get("cpu_utilization_pct", 0.0)) or 0.0),
                    "mem_capacity": 100.0,
                    "mem_used": float(node.get("memory_pct", node.get("memory_utilization_pct", 0.0)) or 0.0),
                }
                for node in nodes
            ],
        }
    }


def row_to_state(row: dict[str, str], *, state_dim: int = OFFLINE_STATE_DIM) -> list[float]:
    """Compact proxy state vector from a controller action log row."""
    nodes = _parse_nodes(row)
    node_utils = [
        max(
            float(node.get("cpu_pct", node.get("cpu_utilization_pct", 0.0)) or 0.0),
            float(node.get("memory_pct", node.get("memory_utilization_pct", 0.0)) or 0.0),
        )
        for node in nodes
    ]
    mean_util = sum(node_utils) / len(node_utils) if node_utils else _float(row, "cluster_peak_util_pct") / 100.0
    max_util = max(node_utils) if node_utils else _float(row, "cluster_peak_util_pct") / 100.0

    sla = str(row.get("sla_status", "healthy")).lower()
    sla_warning = 1.0 if sla == "warning" else 0.0
    sla_critical = 1.0 if sla == "critical" else 0.0

    features = [
        _float(row, "cluster_cpu_avg_pct") / 100.0,
        _float(row, "cluster_memory_avg_pct") / 100.0,
        _float(row, "cluster_network_avg_pct") / 100.0,
        _float(row, "cluster_peak_util_pct") / 100.0,
        _float(row, "success_rate", 100.0) / 100.0,
        _float(row, "old_replicas") / 10.0,
        _float(row, "new_replicas") / 10.0,
        1.0 if _bool(row, "experiment_running") else 0.0,
        1.0 if _bool(row, "accepted") else 0.0,
        min(1.0, _float(row, "latency_ms") / 1000.0),
        mean_util / 100.0 if mean_util > 1.0 else mean_util,
        max_util / 100.0 if max_util > 1.0 else max_util,
        _float(row, "node_count") / 10.0,
        sla_warning,
        sla_critical,
    ]

    for node in nodes[:6]:
        features.append(float(node.get("cpu_pct", node.get("cpu_utilization_pct", 0.0)) or 0.0) / 100.0)
        features.append(float(node.get("memory_pct", node.get("memory_utilization_pct", 0.0)) or 0.0) / 100.0)

    while len(features) < state_dim:
        features.append(0.0)
    return [round(value, 6) for value in features[:state_dim]]


def action_idx(row: dict[str, str]) -> int:
    return ACTION_TO_IDX.get(str(row.get("action", "maintain")), 1)


def transition_reward(current: dict[str, str], nxt: dict[str, str]) -> float:
    preview = _float(nxt, "reward_preview", default=-999.0)
    if preview > -900:
        reward = preview
    else:
        reward = reward_from_observation(row_to_observation(nxt), action_idx(current))
    if not _bool(current, "accepted"):
        reward -= 0.2
    return round(reward, 6)


def _is_terminal(prev: dict[str, str], nxt: dict[str, str]) -> bool:
    prev_status = str(prev.get("experiment_status", "")).lower()
    next_status = str(nxt.get("experiment_status", "")).lower()
    if next_status in TERMINAL_STATUSES and prev_status in {"running", "stopping", ""}:
        return True
    return False


def build_transitions(rows: list[dict[str, str]], *, state_dim: int = OFFLINE_STATE_DIM) -> list[dict[str, Any]]:
    """Convert sorted controller action rows into (s, a, r, s', done) transitions."""
    if len(rows) < 2:
        return []

    ordered = sorted(rows, key=lambda row: _float(row, "timestamp"))
    transitions: list[dict[str, Any]] = []

    for index in range(len(ordered) - 1):
        current = ordered[index]
        nxt = ordered[index + 1]
        state = row_to_state(current, state_dim=state_dim)
        next_state = row_to_state(nxt, state_dim=state_dim)
        act = action_idx(current)
        reward = transition_reward(current, nxt)
        done = _is_terminal(current, nxt) or index == len(ordered) - 2

        record: dict[str, Any] = {
            "transition_id": index,
            "timestamp": _float(current, "timestamp"),
            "next_timestamp": _float(nxt, "timestamp"),
            "controller": current.get("controller", ""),
            "service": current.get("service", ""),
            "action": current.get("action", ""),
            "action_idx": act,
            "reward": reward,
            "done": done,
            "experiment_id": current.get("experiment_id", ""),
            "experiment_status": current.get("experiment_status", ""),
            "accepted": _bool(current, "accepted"),
            "mode": current.get("mode", ""),
        }
        for dim, value in enumerate(state):
            record[f"state_{dim}"] = value
        for dim, value in enumerate(next_state):
            record[f"next_state_{dim}"] = value
        transitions.append(record)

    return transitions


def _load_action_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _collect_action_rows(root: Path, *, include_dry_run: bool) -> tuple[list[dict[str, str]], list[str]]:
    controllers_dir = root / "logs" / "controllers"
    rows: list[dict[str, str]] = []
    sources: list[str] = []
    for filename in SOURCE_FILES:
        if filename == "dry_run_history.csv" and not include_dry_run:
            continue
        path = controllers_dir / filename
        loaded = _load_action_rows(path)
        if loaded:
            rows.extend(loaded)
            sources.append(filename)
    return rows, sources


def prepare_offline_transitions(
    base_dir: Path | None = None,
    *,
    include_dry_run: bool = True,
    state_dim: int = OFFLINE_STATE_DIM,
) -> dict[str, Any]:
    """Build offline RL transitions without writing files."""
    settings = get_settings()
    root = base_dir or settings.data_dir
    rows, sources = _collect_action_rows(root, include_dry_run=include_dry_run)
    transitions = build_transitions(rows, state_dim=state_dim)
    return {
        "sources": sources,
        "source_rows": len(rows),
        "transitions": transitions,
        "transition_count": len(transitions),
        "state_dim": state_dim,
    }


def export_offline_transitions(
    base_dir: Path | None = None,
    *,
    include_dry_run: bool = True,
    state_dim: int = OFFLINE_STATE_DIM,
) -> dict[str, Any]:
    """Build offline RL transitions from controller CSV logs and persist them."""
    settings = get_settings()
    root = base_dir or settings.data_dir
    prepared = prepare_offline_transitions(
        root,
        include_dry_run=include_dry_run,
        state_dim=state_dim,
    )
    transitions = prepared["transitions"]
    output_dir = root / "logs" / "offline_training"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time())
    output_path = output_dir / f"transitions_{timestamp}.csv"

    fieldnames = [
        "transition_id",
        "timestamp",
        "next_timestamp",
        "controller",
        "service",
        "action",
        "action_idx",
        "reward",
        "done",
        "experiment_id",
        "experiment_status",
        "accepted",
        "mode",
        *[f"state_{idx}" for idx in range(state_dim)],
        *[f"next_state_{idx}" for idx in range(state_dim)],
    ]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in transitions:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    meta_path = output_dir / f"transitions_{timestamp}.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "state_dim": state_dim,
                "action_space": list(ACTION_TO_IDX.keys()),
                "action_indices": ACTION_TO_IDX,
                "sources": prepared["sources"],
                "source_rows": prepared["source_rows"],
                "transitions": len(transitions),
                "format": "(state, action_idx, reward, next_state, done)",
                "state_features": [
                    "cluster_cpu_avg_pct",
                    "cluster_memory_avg_pct",
                    "cluster_network_avg_pct",
                    "cluster_peak_util_pct",
                    "success_rate",
                    "old_replicas",
                    "new_replicas",
                    "experiment_running",
                    "accepted",
                    "controller_latency_ms",
                    "mean_node_util",
                    "max_node_util",
                    "node_count",
                    "sla_warning",
                    "sla_critical",
                    "per_node_cpu/memory (up to 6 nodes)",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    latest_path = output_dir / "transitions_latest.csv"
    latest_path.write_text(output_path.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "path": str(output_path.relative_to(root)),
        "meta_path": str(meta_path.relative_to(root)),
        "latest_path": str(latest_path.relative_to(root)),
        "sources": prepared["sources"],
        "source_rows": prepared["source_rows"],
        "transitions": len(transitions),
        "state_dim": state_dim,
    }
