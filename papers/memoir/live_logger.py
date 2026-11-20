"""Append-only live metrics logger for real MEMOIR controller runs."""

from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any


class LiveMetricsLogger:
    """Thread-safe CSV/JSONL writer for plot-ready live experiment metrics."""

    STEP_FIELDS = [
        "timestamp",
        "wall_time_iso",
        "experiment_id",
        "target_service",
        "action",
        "action_delta",
        "replicas_before",
        "replicas_after",
        "cpu_pct",
        "mem_pct",
        "p95_ms",
        "success_pct",
        "pressure",
        "reward",
        "quality_z",
        "s_sla",
        "s_res",
        "s_stab",
        "efficiency",
        "overprovision",
        "sla_violation",
        "imin",
        "imax",
        "omega_lat",
        "omega_res",
        "omega_stab",
        "guidance_source",
        "retrieved_count",
        "mean_retrieved_z",
        "mean_retrieval_similarity",
        "dreamer_ms",
        "faiss_ms",
        "total_decision_ms",
        "epsilon",
        "steps",
        "memory_size",
    ]

    def __init__(self, run_dir: Path, *, step_format: str = "csv") -> None:
        if step_format not in {"csv", "jsonl"}:
            raise ValueError("step_format must be csv or jsonl")
        self.step_format = step_format
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.step_path = self.run_dir / f"live_step_metrics.{step_format}"
        self.llm_path = self.run_dir / "live_llm_guidance.jsonl"
        self.event_path = self.run_dir / "live_events.jsonl"
        self._lock = threading.Lock()
        if step_format == "csv" and not self.step_path.exists():
            with self.step_path.open("w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.STEP_FIELDS).writeheader()

    def log_step(self, row: dict[str, Any]) -> None:
        payload = {k: row.get(k, "") for k in self.STEP_FIELDS}
        with self._lock:
            if self.step_format == "jsonl":
                with self.step_path.open("a") as f:
                    f.write(json.dumps(payload, allow_nan=False) + "\n")
                return
            with self.step_path.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=self.STEP_FIELDS).writerow(payload)

    def log_llm(self, record: dict[str, Any]) -> None:
        record = {**record, "timestamp": time.time()}
        with self._lock:
            with self.llm_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

    def log_event(self, event_type: str, **payload: Any) -> None:
        record = {"timestamp": time.time(), "event": event_type, **payload}
        with self._lock:
            with self.event_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
