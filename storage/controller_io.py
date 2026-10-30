"""Persist controller state and action history."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from telemetry.schemas.config import get_settings

ACTION_HISTORY_FIELDS = [
    "timestamp",
    "controller",
    "service",
    "observation_type",
    "action",
    "old_replicas",
    "new_replicas",
    "accepted",
    "rejection_reason",
    "latency_ms",
    "success_rate",
    "sla_status",
    "mode",
    "reward_preview",
    "experiment_running",
    "experiment_id",
    "experiment_status",
    "cluster_cpu_avg_pct",
    "cluster_memory_avg_pct",
    "cluster_network_avg_pct",
    "cluster_peak_util_pct",
    "node_count",
    "node_utilization_json",
]


class ControllerStorage:
    """CSV + JSON persistence for controller lifecycle."""

    def __init__(self, base_dir: Path | None = None) -> None:
        settings = get_settings()
        self.base_dir = base_dir or settings.data_dir
        self.controller_dir = self.base_dir / "logs" / "controllers"
        self.controller_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.controller_dir / "state.json"
        self.action_history_path = self.controller_dir / "action_history.csv"
        self.dry_run_history_path = self.controller_dir / "dry_run_history.csv"
        self.validation_errors_path = self.controller_dir / "validation_errors.csv"
        self._ensure_action_csv(self.action_history_path)
        self._ensure_action_csv(self.dry_run_history_path)

    def _ensure_action_csv(self, path: Path) -> None:
        if not path.exists():
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=ACTION_HISTORY_FIELDS)
                writer.writeheader()
            return

        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            existing_fields = list(reader.fieldnames or [])
            rows = list(reader)

        missing = [field for field in ACTION_HISTORY_FIELDS if field not in existing_fields]
        if not missing:
            return

        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ACTION_HISTORY_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in ACTION_HISTORY_FIELDS})

    def load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def append_action(self, row: dict[str, Any], dry_run: bool = False) -> None:
        path = self.dry_run_history_path if dry_run else self.action_history_path
        self._ensure_action_csv(path)
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ACTION_HISTORY_FIELDS, extrasaction="ignore")
            writer.writerow({field: row.get(field, "") for field in ACTION_HISTORY_FIELDS})
        # Dual-write HPA actions into the active HPA run folder (if configured).
        if not dry_run and str(row.get("controller", "")).lower() == "hpa":
            self._append_hpa_run_action(row)

    def _hpa_run_dir(self) -> Path | None:
        pointer = self.base_dir / "logs" / "agents" / "hpa" / "latest_run.txt"
        latest = self.base_dir / "logs" / "agents" / "hpa" / "latest"
        if pointer.exists():
            try:
                path = Path(pointer.read_text(encoding="utf-8").strip())
                if path.is_dir():
                    return path
            except OSError:
                pass
        if latest.exists():
            try:
                path = latest.resolve()
                if path.is_dir():
                    return path
            except OSError:
                pass
        return None

    def _append_hpa_run_action(self, row: dict[str, Any]) -> None:
        run_dir = self._hpa_run_dir()
        if run_dir is None:
            return
        path = run_dir / "action_history.csv"
        self._ensure_action_csv(path)
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ACTION_HISTORY_FIELDS, extrasaction="ignore")
            writer.writerow({field: row.get(field, "") for field in ACTION_HISTORY_FIELDS})

    def append_validation_error(self, controller: str, message: str) -> None:
        exists = self.validation_errors_path.exists()
        with self.validation_errors_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if not exists:
                writer.writerow(["timestamp", "controller", "message"])
            writer.writerow([time.time(), controller, message])

    def load_action_history(self, limit: int = 50) -> list[dict[str, str]]:
        return self._load_csv_tail(self.action_history_path, limit)

    def load_dry_run_history(self, limit: int = 50) -> list[dict[str, str]]:
        return self._load_csv_tail(self.dry_run_history_path, limit)

    def load_timeline(self, limit: int = 30) -> list[dict[str, str]]:
        actions = self._load_csv_tail(self.action_history_path, limit)
        dry = self._load_csv_tail(self.dry_run_history_path, limit)
        combined = actions + dry
        combined.sort(key=lambda r: float(r.get("timestamp", 0)), reverse=True)
        return combined[:limit]

    def _load_csv_tail(self, path: Path, limit: int) -> list[dict[str, str]]:
        if not path.exists():
            return []
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return rows[-limit:]
